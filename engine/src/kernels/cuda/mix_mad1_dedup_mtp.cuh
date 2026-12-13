#pragma once
// Split part of mix_mad1_gfx1101.cu: dedup MoE (with opt-in VGPR128 split) + MTP Q4 kernels.
// RX 7800 XT (gfx1101, Wave32, ROCm 10.2 / HIP) exclusive optimizations:
// pure Wave32 DPP (permlanex16 + mov_dpp), WGP-safe lgkmcnt(0)-only LDS barriers,
// LDS bank-conflict padding, and tuned __launch_bounds__.
namespace strata::kernels {

// ============================================================================
// Wave 4A: Deduplicated Batched MoE (T = 2..4, M = T * top_k <= 32)
// ============================================================================
namespace {

// RDNA3 (gfx1101) WGP-safe lgkmcnt(0)-only LDS barrier: avoids draining in-flight VMEM loads.
__device__ __forceinline__ void mix_dedup_lds_barrier() {
#if defined(__HIP_PLATFORM_AMD__) && (defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__))
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_waitcnt(0x7 | (0x3f << 10));  // lgkmcnt(0) only
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// Pure Wave32 DPP float sum reduction (permlanex16 + mov_dpp row_xmask): zero ds_bpermute traffic on GFX11/GFX12.
__device__ __forceinline__ float mix_dedup_wave32_sum_dpp(float v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v += __int_as_float(__builtin_amdgcn_permlanex16(__float_as_int(v), __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off, 32);
    return v;
#endif
}

// Pure Wave32 DPP int32 max reduction (permlanex16 + mov_dpp row_xmask).
__device__ __forceinline__ int mix_dedup_wave32_max_i32_dpp(int v) {
#if defined(__HIP_PLATFORM_AMD__) && defined(__AMDGCN_WAVEFRONT_SIZE) && __AMDGCN_WAVEFRONT_SIZE == 32
    v = max(v, __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xfedcba98u, false, false));
    v = max(v, __builtin_amdgcn_mov_dpp(v, 0x168, 0xf, 0xf, false));
    v = max(v, __builtin_amdgcn_mov_dpp(v, 0x164, 0xf, 0xf, false));
    v = max(v, __builtin_amdgcn_mov_dpp(v, 0x162, 0xf, 0xf, false));
    v = max(v, __builtin_amdgcn_mov_dpp(v, 0x161, 0xf, 0xf, false));
    return v;
#elif defined(__HIP_PLATFORM_AMD__)
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor(v, off, 32));
    return v;
#else
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = max(v, __shfl_xor_sync(0xffffffffu, v, off, 32));
    return v;
#endif
}

__global__ void __launch_bounds__(64, 4)
moe_dedup_plan_kernel(
    const int32_t* __restrict__ top_ids,
    Mix1DedupPlan* __restrict__ plan,
    int T,
    int top_k) {
    const int M = min(T * top_k, 40);  // bounded to Mix1DedupPlan::groups[40] capacity
    if (M <= 0) return;
    const int tid = static_cast<int>(threadIdx.x);
    __shared__ int32_t s_ids[64];
    __shared__ uint8_t s_rep[64];
    const int32_t my_eid = (tid < M) ? top_ids[tid] : -1;
    s_ids[tid] = my_eid;
    mix_dedup_lds_barrier();

    bool is_rep = (tid < M && my_eid >= 0);
    if (is_rep) {
        for (int j = 0; j < tid; ++j) {
            if (s_ids[j] == my_eid) {
                is_rep = false;
                break;
            }
        }
    }
    s_rep[tid] = is_rep ? 1 : 0;
    mix_dedup_lds_barrier();

    int n_uniq = 0;
    int g = 0;
    for (int j = 0; j < M; ++j) {
        if (j < tid) g += s_rep[j];
        n_uniq += s_rep[j];
    }

    if (is_rep) {
        Mix1DedupGroup grp{};
        grp.eid = my_eid;
        uint8_t cnt = 0;
        for (int j = tid; j < M; ++j) {
            if (s_ids[j] == my_eid && cnt < 5) {
                grp.slots[cnt] = static_cast<uint8_t>(j);
                grp.toks[cnt] = static_cast<uint8_t>(j / top_k);
                ++cnt;
            }
        }
        grp.count = cnt;
        plan->groups[g] = grp;
    }

    if (tid >= n_uniq && tid < M) {
        Mix1DedupGroup empty{};
        empty.eid = -1;
        empty.count = 0;
        plan->groups[tid] = empty;
    }
}

template <int B, int NUM_WAVES, int CHUNK_ROWS, int C, int SMEM_C, bool USE_DPP = false>
__device__ __forceinline__ void mix_mad1_chunk_multi_device(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ f32_scale,
    const float* const (&x_ptrs)[C],
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][CHUNK_ROWS][SMEM_C],
    float (&out_vals)[C],
    int tid) {
    const int run_base = (chunk_base / kRunRows) * kRunRows;
    const int chunk_in_run = chunk_base - run_base;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;

    const int nkb = K / kBlockK;
    const size_t row_bytes = (static_cast<size_t>(K) * B + 7u) / 8u;
    constexpr size_t kBlkBytes = (kBlockK * B) / 8;
    constexpr uint32_t kCodeMask = (1u << B) - 1u;
    constexpr int kSpan = (12 + B - 1) / B;

    float row_acc[CHUNK_ROWS][C];
#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            row_acc[r][c] = 0.0f;
        }
    }

    for (int blk_k = wave_id; blk_k < nkb; blk_k += NUM_WAVES) {
        const size_t blk_byte_off = static_cast<size_t>(blk_k) * kBlkBytes;
        float4 xv[C];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            xv[c] = reinterpret_cast<const float4*>(x_ptrs[c] + blk_k * kBlockK)[lane];
        }

        // Software-pipelined 4-deep VRAM prefetch across warmup + CHUNK_ROWS
        uint32_t w_warm[kSpan > 1 ? (kSpan - 1) : 1];
#pragma unroll
        for (int m = kSpan - 1; m >= 1; --m) {
            const int r_in_run = (chunk_in_run - m + kRunRows) & (kRunRows - 1);
            const uint8_t* rp = codes + static_cast<size_t>(run_base + r_in_run) * row_bytes + blk_byte_off;
            w_warm[kSpan - 1 - m] = load_raw_word<B>(rp, lane);
        }
        uint32_t w_pipe[4];
#pragma unroll
        for (int p = 0; p < 4 && p < CHUNK_ROWS; ++p) {
            w_pipe[p] = load_raw_word<B>(codes + static_cast<size_t>(chunk_base + p) * row_bytes + blk_byte_off, lane);
        }

        uint32_t s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma unroll
        for (int m = 0; m < kSpan - 1; ++m) {
            const uint32_t c4 = unpack_4codes<B>(w_warm[m], lane);
            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;
        }

#pragma unroll
        for (int r = 0; r < CHUNK_ROWS; ++r) {
            const uint32_t c4 = unpack_4codes<B>(w_pipe[r & 3], lane);
            if (r + 4 < CHUNK_ROWS) {
                w_pipe[r & 3] = load_raw_word<B>(codes + static_cast<size_t>(chunk_base + r + 4) * row_bytes + blk_byte_off, lane);
            }

            s0 = ((s0 << B) | ((c4 >> (0 * B)) & kCodeMask)) & kStateMask;
            s1 = ((s1 << B) | ((c4 >> (1 * B)) & kCodeMask)) & kStateMask;
            s2 = ((s2 << B) | ((c4 >> (2 * B)) & kCodeMask)) & kStateMask;
            s3 = ((s3 << B) | ((c4 >> (3 * B)) & kCodeMask)) & kStateMask;

            const float q0 = mad1_decode_q(s0, mad_a, mad_b);
            const float q1 = mad1_decode_q(s1, mad_a, mad_b);
            const float q2 = mad1_decode_q(s2, mad_a, mad_b);
            const float q3 = mad1_decode_q(s3, mad_a, mad_b);

#pragma unroll
            for (int c = 0; c < C; ++c) {
                float acc = q0 * xv[c].x;
                acc = fmaf(q1, xv[c].y, acc);
                acc = fmaf(q2, xv[c].z, acc);
                acc = fmaf(q3, xv[c].w, acc);
                row_acc[r][c] += acc;
            }
        }
    }

#pragma unroll
    for (int r = 0; r < CHUNK_ROWS; ++r) {
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float acc = row_acc[r][c];
            if constexpr (USE_DPP) {
                acc = mix_dedup_wave32_sum_dpp(acc);
            } else {
#if defined(__HIP_PLATFORM_AMD__)
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor(acc, off, 32);
                }
#else
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    acc += __shfl_xor_sync(0xffffffffu, acc, off, 32);
                }
#endif
            }
            if (lane == 0) smem[wave_id][r][c] = acc;
        }
    }
    mix_dedup_lds_barrier();

    if (tid < CHUNK_ROWS) {
        const float sc = f32_scale[chunk_base + tid];
#pragma unroll
        for (int c = 0; c < C; ++c) {
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < NUM_WAVES; ++w) sum += smem[w][tid][c];
            out_vals[c] = sum * sc;
        }
    }
}

template <int NUM_WAVES, int CHUNK_ROWS, int C, int SMEM_C, bool USE_DPP = false>
__device__ __forceinline__ void dispatch_dedup_bits(
    const Mix1ExpertDesc& desc,
    const float* const (&x_ptrs)[C],
    int chunk_base,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    float (&smem)[NUM_WAVES][CHUNK_ROWS][SMEM_C],
    float (&out_vals)[C],
    int tid) {
    switch (desc.bits) {
        case 2:
            mix_mad1_chunk_multi_device<2, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        case 3:
            mix_mad1_chunk_multi_device<3, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        case 4:
            mix_mad1_chunk_multi_device<4, NUM_WAVES, CHUNK_ROWS, C, SMEM_C, USE_DPP>(desc.codes, desc.scale, x_ptrs, chunk_base, K, mad_a, mad_b, smem, out_vals, tid);
            break;
        default:
#pragma unroll
            for (int c = 0; c < C; ++c) out_vals[c] = 0.0f;
            break;
    }
}

template <int MAX_C, bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
moe_dedup_gate_up_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt <= 0 || grp.eid < 0) return;

    __shared__ float smem16[4][16][2];
    constexpr int kSmem8C = (MAX_C >= 3 ? (MAX_C | 1) : 1);  // odd inner stride reduces LDS bank conflicts at MAX_C=4
    __shared__ float smem8[4][8][kSmem8C];
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[grp.eid];

    if (cnt == 1) {
        const float* x_ptrs[1] = {x_rot + static_cast<size_t>(grp.toks[0]) * n_embd};
        float out_vals[1];
        dispatch_dedup_bits<4, 16, 1, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
        }
    } else if (cnt == 2 || MAX_C <= 2) {
        const float* x_ptrs[2] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[2];
            dispatch_dedup_bits<4, 8, 2, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
            if (tid < 8) {
                d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
            }
            if (sub == 0) mix_dedup_lds_barrier();
        }
    } else if constexpr (MAX_C >= 3) {
        if (cnt == 3 || MAX_C == 3) {
            const float* x_ptrs[3] = {
                x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                x_rot + static_cast<size_t>(grp.toks[2]) * n_embd};
            for (int sub = 0; sub < 2; ++sub) {
                float out_vals[3];
                dispatch_dedup_bits<4, 8, 3, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                if (tid < 8) {
                    d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                    d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                    d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                }
                if (sub == 0) mix_dedup_lds_barrier();
            }
        } else if constexpr (MAX_C >= 4) {
            if (cnt == 4 || MAX_C == 4) {
                const float* x_ptrs[4] = {
                    x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[3]) * n_embd};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[4];
                    dispatch_dedup_bits<4, 8, 4, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
                    }
                    if (sub == 0) mix_dedup_lds_barrier();
                }
            } else if constexpr (MAX_C >= 5) {
                const float* x_ptrs[5] = {
                    x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[3]) * n_embd,
                    x_rot + static_cast<size_t>(grp.toks[4]) * n_embd};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[5];
                    dispatch_dedup_bits<4, 8, 5, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
                        d_gu[static_cast<size_t>(grp.slots[4]) * n_out + chunk_base + sub * 8 + tid] = out_vals[4];
                    }
                    if (sub == 0) mix_dedup_lds_barrier();
                }
            }
        }
    }
}

template <int MAX_C, int NUM_WAVES = 4, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32, 4)
moe_dedup_down_batch_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_down_tmp,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt <= 0 || grp.eid < 0) return;

    __shared__ float smem16[NUM_WAVES][16][2];
    constexpr int kSmem8C = (MAX_C >= 3 ? (MAX_C | 1) : 1);  // odd inner stride reduces LDS bank conflicts at MAX_C=4
    __shared__ float smem8[NUM_WAVES][8][kSmem8C];
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;
    const Mix1ExpertDesc desc = table[grp.eid];

    if (cnt == 1) {
        const size_t s0 = grp.slots[0];
        const float* x_ptrs[1] = {d_h_rot + s0 * n_ff};
        float out_vals[1];
        dispatch_dedup_bits<NUM_WAVES, 16, 1, 2, USE_DPP>(desc, x_ptrs, chunk_base, n_ff, mad_a, mad_b, smem16, out_vals, tid);
        if (tid < 16) {
            d_down_tmp[s0 * n_embd + chunk_base + tid] = out_vals[0];
        }
    } else if (cnt == 2 || MAX_C <= 2) {
        const size_t s0 = grp.slots[0];
        const size_t s1 = grp.slots[1];
        const float* x_ptrs[2] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[2];
            dispatch_dedup_bits<NUM_WAVES, 8, 2, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
            if (tid < 8) {
                d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
            }
            if (sub == 0) mix_dedup_lds_barrier();
        }
    } else if constexpr (MAX_C >= 3) {
        if (cnt == 3 || MAX_C == 3) {
            const size_t s0 = grp.slots[0];
            const size_t s1 = grp.slots[1];
            const size_t s2 = grp.slots[2];
            const float* x_ptrs[3] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff};
            for (int sub = 0; sub < 2; ++sub) {
                float out_vals[3];
                dispatch_dedup_bits<NUM_WAVES, 8, 3, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                if (tid < 8) {
                    d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                    d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                    d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                }
                if (sub == 0) mix_dedup_lds_barrier();
            }
        } else if constexpr (MAX_C >= 4) {
            if (cnt == 4 || MAX_C == 4) {
                const size_t s0 = grp.slots[0];
                const size_t s1 = grp.slots[1];
                const size_t s2 = grp.slots[2];
                const size_t s3 = grp.slots[3];
                const float* x_ptrs[4] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff, d_h_rot + s3 * n_ff};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[4];
                    dispatch_dedup_bits<NUM_WAVES, 8, 4, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_down_tmp[s3 * n_embd + chunk_base + sub * 8 + tid] = out_vals[3];
                    }
                    if (sub == 0) mix_dedup_lds_barrier();
                }
            } else if constexpr (MAX_C >= 5) {
                const size_t s0 = grp.slots[0];
                const size_t s1 = grp.slots[1];
                const size_t s2 = grp.slots[2];
                const size_t s3 = grp.slots[3];
                const size_t s4 = grp.slots[4];
                const float* x_ptrs[5] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff, d_h_rot + s3 * n_ff, d_h_rot + s4 * n_ff};
                for (int sub = 0; sub < 2; ++sub) {
                    float out_vals[5];
                    dispatch_dedup_bits<NUM_WAVES, 8, 5, kSmem8C, USE_DPP>(desc, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem8, out_vals, tid);
                    if (tid < 8) {
                        d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                        d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                        d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                        d_down_tmp[s3 * n_embd + chunk_base + sub * 8 + tid] = out_vals[3];
                        d_down_tmp[s4 * n_embd + chunk_base + sub * 8 + tid] = out_vals[4];
                    }
                    if (sub == 0) mix_dedup_lds_barrier();
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256, 4)
mix_moe_combine_shared_hc_inject_batch_kernel(
    float* __restrict__ d_h,
    const float* __restrict__ d_down_tmp,
    const float* __restrict__ d_top_weights,
    const float* __restrict__ d_shared,
    const float* __restrict__ d_sg,
    const float* __restrict__ d_raw,
    int top_k,
    int hc,
    int D) {
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int D4 = D >> 2;
    if (d4 >= D4) return;
    const int tok = static_cast<int>(blockIdx.y);

    const float* tw = d_top_weights + static_cast<size_t>(tok) * top_k;
    const float4* down4 = reinterpret_cast<const float4*>(d_down_tmp + static_cast<size_t>(tok) * top_k * D);

    float4 routed = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int slot = 0; slot < top_k; ++slot) {
        const float w = tw[slot];
        if (w == 0.0f) continue;  // skip pruned slots (eid == -1) to avoid 0 * stale NaN/Inf
        const float4 v = down4[static_cast<size_t>(slot) * D4 + d4];
        routed.x = fmaf(w, v.x, routed.x);
        routed.y = fmaf(w, v.y, routed.y);
        routed.z = fmaf(w, v.z, routed.z);
        routed.w = fmaf(w, v.w, routed.w);
    }

    const float g = 1.0f / (1.0f + __expf(-d_sg[tok]));
    const float4 sh = reinterpret_cast<const float4*>(d_shared + static_cast<size_t>(tok) * D)[d4];
    const float y0 = fmaf(g, sh.x, routed.x);
    const float y1 = fmaf(g, sh.y, routed.y);
    const float y2 = fmaf(g, sh.z, routed.z);
    const float y3 = fmaf(g, sh.w, routed.w);

    const float inv_hc = 1.0f / static_cast<float>(hc);
    const float* raw_t = d_raw + static_cast<size_t>(tok) * hc;
    const size_t h_tok_base = static_cast<size_t>(tok) * hc * D;
    for (int c = 0; c < hc; ++c) {
        const float inj = 2.0f / (1.0f + __expf(-raw_t[c] * inv_hc));
        float4* hp = reinterpret_cast<float4*>(d_h + h_tok_base + static_cast<size_t>(c) * D) + d4;
        float4 hv = *hp;
        hv.x = fmaf(y0, inj, hv.x);
        hv.y = fmaf(y1, inj, hv.y);
        hv.z = fmaf(y2, inj, hv.z);
        hv.w = fmaf(y3, inj, hv.w);
        *hp = hv;
    }
}

}  // namespace

}  // namespace strata::kernels
#include "mix_mad1_moe_dedup_vgpr128.cuh"
namespace strata::kernels {

void mix_mad1_moe_topk_dedup_gate_up_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (!d_gate_up_table || !d_x_rot || !d_gu || !d_plan ||
        T <= 0 || T > 5 || top_k <= 0 || T * top_k > 40 || n_embd <= 0 || n_ff <= 0 ||
        (n_embd % kBlockK) != 0 || (n_ff % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int M = T * top_k;
    const int n_gu = 2 * n_ff;

    if (d_x != nullptr) {
        hipLaunchKernelGGL(
            fwht128_batch_kernel,
            dim3(static_cast<unsigned>(n_embd / kBlockK), static_cast<unsigned>(T)),
            dim3(32),
            0, s,
            d_x, d_x_rot, n_embd);
    }

    if (d_top_ids != nullptr) {
        hipLaunchKernelGGL(
            moe_dedup_plan_kernel,
            dim3(1),
            dim3(64),
            0, s,
            d_top_ids, d_plan, T, top_k);
    }

    const bool use_dpp = env_mix_dpp_reduce();
    auto launch_gu = [&](auto max_c_tag) {
        constexpr int MC = decltype(max_c_tag)::value;
        const dim3 grid_gu(static_cast<unsigned>(n_gu / 16), static_cast<unsigned>(M));
        if (use_dpp) {
            hipLaunchKernelGGL((moe_dedup_gate_up_batch_kernel<MC, true>), grid_gu, dim3(128), 0, s,
                               d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        } else {
            hipLaunchKernelGGL((moe_dedup_gate_up_batch_kernel<MC, false>), grid_gu, dim3(128), 0, s,
                               d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        }
    };
    const bool use_vgpr128 = mix_moe_dedup_vgpr128_enabled() && (T >= 1 && T <= 4);
    if (use_vgpr128) {
        if (use_dpp) {
            launch_moe_dedup_gate_up_vgpr128<true>(
                d_gate_up_table, d_plan, d_x_rot, d_gu, T, M, n_gu, n_embd, mad_a, mad_b, s);
        } else {
            launch_moe_dedup_gate_up_vgpr128<false>(
                d_gate_up_table, d_plan, d_x_rot, d_gu, T, M, n_gu, n_embd, mad_a, mad_b, s);
        }
    } else {
        switch (T) {
            case 2: launch_gu(std::integral_constant<int, 2>{}); break;
            case 3: launch_gu(std::integral_constant<int, 3>{}); break;
            case 4: launch_gu(std::integral_constant<int, 4>{}); break;
            default: launch_gu(std::integral_constant<int, 5>{}); break;
        }
    }
}

void mix_mad1_moe_topk_dedup_down_batch_f32(
    const Mix1ExpertDesc* d_down_table,
    const float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    const Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (!d_down_table || !d_gu || !d_h_rot || !d_down_tmp || !d_plan ||
        T <= 0 || T > 5 || top_k <= 0 || T * top_k > 40 || n_embd <= 0 || n_ff <= 0 ||
        (n_embd % kBlockK) != 0 || (n_ff % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int M = T * top_k;

    hipLaunchKernelGGL(
        moe_swiglu_fwht128_kernel,
        dim3(static_cast<unsigned>(n_ff / kBlockK), static_cast<unsigned>(M)),
        dim3(32),
        0, s,
        d_gu, d_h_rot, n_ff);

    const bool use_dpp = env_mix_dpp_reduce();
    const bool use_down_w2 = env_mix_moe_down_w2();
    auto launch_dn = [&](auto max_c_tag) {
        constexpr int MC = decltype(max_c_tag)::value;
        const dim3 grid_dn(static_cast<unsigned>(n_embd / 16), static_cast<unsigned>(M));
        if (use_down_w2) {
            if (use_dpp) {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 2, true>), grid_dn, dim3(64), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            } else {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 2, false>), grid_dn, dim3(64), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            }
        } else {
            if (use_dpp) {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 4, true>), grid_dn, dim3(128), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            } else {
                hipLaunchKernelGGL((moe_dedup_down_batch_kernel<MC, 4, false>), grid_dn, dim3(128), 0, s,
                                   d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
            }
        }
    };
    const bool use_vgpr128 = mix_moe_dedup_vgpr128_enabled() && (T >= 1 && T <= 4);
    if (use_vgpr128) {
        if (use_down_w2) {
            if (use_dpp) {
                launch_moe_dedup_down_vgpr128<2, true>(
                    d_down_table, d_plan, d_h_rot, d_down_tmp, T, M, n_embd, n_ff, mad_a, mad_b, s);
            } else {
                launch_moe_dedup_down_vgpr128<2, false>(
                    d_down_table, d_plan, d_h_rot, d_down_tmp, T, M, n_embd, n_ff, mad_a, mad_b, s);
            }
        } else {
            if (use_dpp) {
                launch_moe_dedup_down_vgpr128<4, true>(
                    d_down_table, d_plan, d_h_rot, d_down_tmp, T, M, n_embd, n_ff, mad_a, mad_b, s);
            } else {
                launch_moe_dedup_down_vgpr128<4, false>(
                    d_down_table, d_plan, d_h_rot, d_down_tmp, T, M, n_embd, n_ff, mad_a, mad_b, s);
            }
        }
    } else {
        switch (T) {
            case 2: launch_dn(std::integral_constant<int, 2>{}); break;
            case 3: launch_dn(std::integral_constant<int, 3>{}); break;
            case 4: launch_dn(std::integral_constant<int, 4>{}); break;
            default: launch_dn(std::integral_constant<int, 5>{}); break;
        }
    }
}

void mix_mad1_moe_topk_dedup_batch_f32(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1ExpertDesc* d_down_table,
    const int32_t* d_top_ids,
    const float* d_x,
    float* d_x_rot,
    float* d_gu,
    float* d_h_rot,
    float* d_down_tmp,
    Mix1DedupPlan* d_plan,
    int T,
    int top_k,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    void* stream) {
    if (!d_gate_up_table || !d_down_table || !d_x_rot || !d_gu || !d_h_rot || !d_down_tmp || !d_plan ||
        T <= 0 || T > 5 || top_k <= 0 || T * top_k > 40 || n_embd <= 0 || n_ff <= 0 ||
        (n_embd % kBlockK) != 0 || (n_ff % kBlockK) != 0) return;
    mix_mad1_moe_topk_dedup_gate_up_batch_f32(
        d_gate_up_table, d_top_ids, d_x, d_x_rot, d_gu, d_plan, T, top_k, n_embd, n_ff, mad_a, mad_b, stream);
    mix_mad1_moe_topk_dedup_down_batch_f32(
        d_down_table, d_gu, d_h_rot, d_down_tmp, d_plan, T, top_k, n_embd, n_ff, mad_a, mad_b, stream);
}

void mix_moe_combine_shared_hc_inject_batch_f32(
    float* d_h,
    const float* d_down_tmp,
    const float* d_top_weights,
    const float* d_shared,
    const float* d_sg,
    const float* d_raw,
    int T,
    int top_k,
    int hc,
    int D,
    void* stream) {
    if (T <= 0 || top_k <= 0 || D <= 0 || !d_h || !d_down_tmp || !d_top_weights || !d_shared || !d_sg || !d_raw) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int D4 = D >> 2;
    if (D4 <= 0) return;
    const dim3 grid(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(T));
    hipLaunchKernelGGL(
        mix_moe_combine_shared_hc_inject_batch_kernel,
        grid,
        dim3(256),
        0, s,
        d_h, d_down_tmp, d_top_weights, d_shared, d_sg, d_raw, top_k, hc, D);
}

// ============================================================================
// Wave 4B: MTP-only on-the-fly Q4 symmetric Group128 lm_head (2x lower BW)
// ============================================================================
namespace {

__device__ __forceinline__ uint16_t f32_to_bf16_rn(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint32_t quant_q4_nib(int8_t c, float inv) {
    int q = __float2int_rn(static_cast<float>(c) * inv);
    q = q < -7 ? -7 : (q > 7 ? 7 : q);
    return static_cast<uint32_t>(q + 8);
}

__global__ void __launch_bounds__(128, 4)
mix_quantize_i8_to_q4_kernel(
    const int8_t* __restrict__ i8_codes,
    const uint16_t* __restrict__ i8_scale_bf16,
    uint8_t* __restrict__ q4_codes,
    uint16_t* __restrict__ q4_scale_bf16,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const uint32_t* row_c4 = reinterpret_cast<const uint32_t*>(i8_codes + static_cast<size_t>(row) * K);
    const uint16_t* row_si = i8_scale_bf16 + static_cast<size_t>(row) * nkb;
    uint32_t* row_q4_u32 = reinterpret_cast<uint32_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
    uint16_t* row_so = q4_scale_bf16 + static_cast<size_t>(row) * nkb;

    auto quant_blk = [&](int blk) -> uint16_t {
        const uint32_t packed = row_c4[blk * 32 + lane];
        const int8_t c0 = static_cast<int8_t>(packed & 0xFFu);
        const int8_t c1 = static_cast<int8_t>((packed >> 8) & 0xFFu);
        const int8_t c2 = static_cast<int8_t>((packed >> 16) & 0xFFu);
        const int8_t c3 = static_cast<int8_t>((packed >> 24) & 0xFFu);

        int a0 = c0 < 0 ? -static_cast<int>(c0) : static_cast<int>(c0);
        int a1 = c1 < 0 ? -static_cast<int>(c1) : static_cast<int>(c1);
        int a2 = c2 < 0 ? -static_cast<int>(c2) : static_cast<int>(c2);
        int a3 = c3 < 0 ? -static_cast<int>(c3) : static_cast<int>(c3);
        int m = mix_dedup_wave32_max_i32_dpp(max(max(a0, a1), max(a2, a3)));

        const float inv = (m > 0) ? (7.0f / static_cast<float>(m)) : 0.0f;
        if (lane == 0) {
            const float ns = bf16_to_f32(row_si[blk]) * (static_cast<float>(m) * (1.0f / 7.0f));
            row_so[blk] = f32_to_bf16_rn(ns);
        }
        const uint32_t n0 = quant_q4_nib(c0, inv);
        const uint32_t n1 = quant_q4_nib(c1, inv);
        const uint32_t n2 = quant_q4_nib(c2, inv);
        const uint32_t n3 = quant_q4_nib(c3, inv);
        return static_cast<uint16_t>(n0 | (n1 << 4) | (n2 << 8) | (n3 << 12));
    };

    // Interleave pairs of 128-element blocks into 128-byte/wave uint32 stores (halves GEMV loop & loads).
    const int nkb2 = nkb >> 1;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint16_t lo = quant_blk(blk2 * 2);
        const uint16_t hi = quant_blk(blk2 * 2 + 1);
        row_q4_u32[blk2 * 32 + lane] = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    if (nkb & 1) {
        uint16_t* row_q4_u16 = reinterpret_cast<uint16_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
        row_q4_u16[nkb2 * 64 + lane] = quant_blk(nkb - 1);
    }
}

__global__ void __launch_bounds__(128, 4)
mix_q4_bf16g_gemv_kernel(
    const uint8_t* __restrict__ q4_codes,
    const uint16_t* __restrict__ q4_scale_bf16,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K) {
    const int tid = threadIdx.x;
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + wave_id;
    if (row >= N) return;

    const int nkb = K / kBlockK;
    const int nkb2 = nkb >> 1;
    const uint32_t* row_q4_u32 = reinterpret_cast<const uint32_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
    const uint16_t* row_s16 = q4_scale_bf16 + static_cast<size_t>(row) * nkb;

    float sum = 0.0f;
    for (int blk2 = 0; blk2 < nkb2; ++blk2) {
        const uint32_t p32 = row_q4_u32[blk2 * 32 + lane];
        const float gs0 = bf16_to_f32(row_s16[blk2 * 2]);
        const float gs1 = bf16_to_f32(row_s16[blk2 * 2 + 1]);

        const float4 xv0 = reinterpret_cast<const float4*>(x + (blk2 * 2) * kBlockK)[lane];
        float acc0 = static_cast<float>(static_cast<int>(p32 & 0xFu) - 8) * xv0.x;
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 4) & 0xFu) - 8), xv0.y, acc0);
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 8) & 0xFu) - 8), xv0.z, acc0);
        acc0 = fmaf(static_cast<float>(static_cast<int>((p32 >> 12) & 0xFu) - 8), xv0.w, acc0);
        sum = fmaf(acc0, gs0, sum);

        const float4 xv1 = reinterpret_cast<const float4*>(x + (blk2 * 2 + 1) * kBlockK)[lane];
        float acc1 = static_cast<float>(static_cast<int>((p32 >> 16) & 0xFu) - 8) * xv1.x;
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 20) & 0xFu) - 8), xv1.y, acc1);
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 24) & 0xFu) - 8), xv1.z, acc1);
        acc1 = fmaf(static_cast<float>(static_cast<int>((p32 >> 28) & 0xFu) - 8), xv1.w, acc1);
        sum = fmaf(acc1, gs1, sum);
    }
    if (nkb & 1) {
        const uint16_t* row_q4_u16 = reinterpret_cast<const uint16_t*>(q4_codes + static_cast<size_t>(row) * (K >> 1));
        const uint32_t p16 = row_q4_u16[nkb2 * 64 + lane];
        const float gs = bf16_to_f32(row_s16[nkb - 1]);
        const float4 xv = reinterpret_cast<const float4*>(x + (nkb - 1) * kBlockK)[lane];
        float acc = static_cast<float>(static_cast<int>(p16 & 0xFu) - 8) * xv.x;
        acc = fmaf(static_cast<float>(static_cast<int>((p16 >> 4) & 0xFu) - 8), xv.y, acc);
        acc = fmaf(static_cast<float>(static_cast<int>((p16 >> 8) & 0xFu) - 8), xv.z, acc);
        acc = fmaf(static_cast<float>(static_cast<int>((p16 >> 12) & 0xFu) - 8), xv.w, acc);
        sum = fmaf(acc, gs, sum);
    }

    sum = mix_dedup_wave32_sum_dpp(sum);
    if (lane == 0) {
        y[row] = sum;
    }
}

}  // namespace

void mix_quantize_i8_to_q4_f32(
    const int8_t* d_i8_codes,
    const uint16_t* d_i8_scale_bf16,
    uint8_t* d_q4_codes,
    uint16_t* d_q4_scale_bf16,
    int N,
    int K,
    void* stream) {
    if (N <= 0 || K <= 0 || !d_i8_codes || !d_i8_scale_bf16 || !d_q4_codes || !d_q4_scale_bf16) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(
        mix_quantize_i8_to_q4_kernel,
        grid,
        dim3(128),
        0, s,
        d_i8_codes, d_i8_scale_bf16, d_q4_codes, d_q4_scale_bf16, N, K);
}

void mix_q4_bf16g_gemv_f32(
    const uint8_t* d_q4_codes,
    const uint16_t* d_q4_scale_bf16,
    const float* d_x,
    float* d_y,
    int N,
    int K,
    void* stream) {
    if (N <= 0 || K <= 0 || !d_q4_codes || !d_q4_scale_bf16 || !d_x || !d_y) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>((N + 3) / 4));
    hipLaunchKernelGGL(
        mix_q4_bf16g_gemv_kernel,
        grid,
        dim3(128),
        0, s,
        d_q4_codes, d_q4_scale_bf16, d_x, d_y, N, K);
}

namespace {
__global__ void __launch_bounds__(128, 4)
mix_gdn_gates_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int hv,
    int total) {
    const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total) return;
    const int h = i % hv;
    const float v = a[i] + dt_bias[h];
    const float sp = v > 20.0f ? v : log1pf(expf(v));
    gate[i] = sp * ssm_a[h];
    beta[i] = 1.0f / (1.0f + expf(-b[i]));
}
}  // namespace

void mix_gdn_gates_f32(
    const float* d_a,
    const float* d_b,
    const float* d_dt_bias,
    const float* d_ssm_a,
    float* d_gate,
    float* d_beta,
    int hv,
    int T,
    void* stream) {
    if (T <= 0 || hv <= 0 || !d_a || !d_b || !d_dt_bias || !d_ssm_a || !d_gate || !d_beta) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const int total = T * hv;
    hipLaunchKernelGGL(
        mix_gdn_gates_kernel,
        dim3(static_cast<unsigned>((total + 127) / 128)),
        dim3(128),
        0, s,
        d_a, d_b, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, total);
}

namespace {

__global__ void __launch_bounds__(32, 8)
mix_swiglu_fwht128_batch_f32_kernel(
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    float* __restrict__ d_out_rot,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 gv = reinterpret_cast<const float4*>(d_gate + off)[lane];
    const float4 uv = reinterpret_cast<const float4*>(d_up + off)[lane];
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    float4 out4 = {a0, a1, a2, a3};
    reinterpret_cast<float4*>(d_out_rot + off)[lane] = out4;
}

__global__ void __launch_bounds__(32, 8)
mix_swiglu_fwht128_batch_f16_kernel(
    const float* __restrict__ d_gate,
    const float* __restrict__ d_up,
    uint16_t* __restrict__ d_out_rot_f16,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 gv = reinterpret_cast<const float4*>(d_gate + off)[lane];
    const float4 uv = reinterpret_cast<const float4*>(d_up + off)[lane];
    auto silu = [](float v) { return v / (1.0f + __expf(-v)); };
    float a0 = silu(gv.x) * uv.x;
    float a1 = silu(gv.y) * uv.y;
    float a2 = silu(gv.z) * uv.z;
    float a3 = silu(gv.w) * uv.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(d_out_rot_f16 + off)[lane] = u2;
}

__global__ void __launch_bounds__(32, 8)
mix_fwht128_batch_to_f16_kernel(
    const float* __restrict__ d_x,
    float* __restrict__ d_x_rot_f32,
    uint16_t* __restrict__ d_x_rot_f16,
    int K) {
    const int blk = static_cast<int>(blockIdx.x);
    const int tok = static_cast<int>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    const size_t off = static_cast<size_t>(tok) * K + blk * kBlockK;
    const float4 v4 = reinterpret_cast<const float4*>(d_x + off)[lane];
    float a0 = v4.x, a1 = v4.y, a2 = v4.z, a3 = v4.w;
    fwht128_wave32_inplace(a0, a1, a2, a3, lane);
    if (d_x_rot_f32 != nullptr) {
        float4 out4 = {a0, a1, a2, a3};
        reinterpret_cast<float4*>(d_x_rot_f32 + off)[lane] = out4;
    }
    const __half2 h01 = __floats2half2_rn(a0, a1);
    const __half2 h23 = __floats2half2_rn(a2, a3);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(d_x_rot_f16 + off)[lane] = u2;
}

__global__ void __launch_bounds__(256, 4)
mix_gather_rows_f32_to_f16_kernel(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    uint16_t* __restrict__ dst_f16,
    int M,
    int D) {
    const int row = static_cast<int>(blockIdx.y);
    const int d4 = static_cast<int>(blockIdx.x) * blockDim.x + static_cast<int>(threadIdx.x);
    const int D4 = D >> 2;
    if (row >= M || d4 >= D4) return;
    const int src_row = idx[row];
    if (src_row < 0) return;
    const float4 v = reinterpret_cast<const float4*>(src + static_cast<size_t>(src_row) * D)[d4];
    const __half2 h01 = __floats2half2_rn(v.x, v.y);
    const __half2 h23 = __floats2half2_rn(v.z, v.w);
    uint2 u2;
    __builtin_memcpy(&u2.x, &h01, sizeof(uint32_t));
    __builtin_memcpy(&u2.y, &h23, sizeof(uint32_t));
    reinterpret_cast<uint2*>(dst_f16 + static_cast<size_t>(row) * D)[d4] = u2;
}

template <int T>
__global__ void __launch_bounds__(128, 4)
mix_gdn_ab_gates_batch_kernel(
    const float* __restrict__ w_a,
    const float* __restrict__ w_b,
    const float* __restrict__ x,
    const float* __restrict__ dt_bias,
    const float* __restrict__ ssm_a,
    float* __restrict__ gate,
    float* __restrict__ beta,
    int hv,
    int K) {
    // 1 head h per block, 4 Wave32s split K -> 32 blocks, zero d_a/d_b memory traffic!
    // Pad inner dim to odd (T | 1) to eliminate LDS bank conflicts across warps at T=2,4.
    __shared__ float s_a[4][T | 1];
    __shared__ float s_b[4][T | 1];
    const int h = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K4 = K >> 2;
    const float4* wa4 = reinterpret_cast<const float4*>(w_a + static_cast<size_t>(h) * K);
    const float4* wb4 = reinterpret_cast<const float4*>(w_b + static_cast<size_t>(h) * K);

    float acc_a[T];
    float acc_b[T];
#pragma unroll
    for (int t = 0; t < T; ++t) { acc_a[t] = 0.0f; acc_b[t] = 0.0f; }

    for (int i = tid; i < K4; i += 128) {
        const float4 va = wa4[i];
        const float4 vb = wb4[i];
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const float4 xv = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
            acc_a[t] = fmaf(va.x, xv.x, acc_a[t]);
            acc_a[t] = fmaf(va.y, xv.y, acc_a[t]);
            acc_a[t] = fmaf(va.z, xv.z, acc_a[t]);
            acc_a[t] = fmaf(va.w, xv.w, acc_a[t]);
            acc_b[t] = fmaf(vb.x, xv.x, acc_b[t]);
            acc_b[t] = fmaf(vb.y, xv.y, acc_b[t]);
            acc_b[t] = fmaf(vb.z, xv.z, acc_b[t]);
            acc_b[t] = fmaf(vb.w, xv.w, acc_b[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const float sa = mix_dedup_wave32_sum_dpp(acc_a[t]);
        const float sb = mix_dedup_wave32_sum_dpp(acc_b[t]);
        if (lane == 0) { s_a[warp][t] = sa; s_b[warp][t] = sb; }
    }
    mix_dedup_lds_barrier();
    if (tid < T) {
        const float a_val = s_a[0][tid] + s_a[1][tid] + s_a[2][tid] + s_a[3][tid];
        const float b_val = s_b[0][tid] + s_b[1][tid] + s_b[2][tid] + s_b[3][tid];
        const float v = a_val + dt_bias[h];
        const float sp = v > 20.0f ? v : log1pf(expf(v));
        gate[static_cast<size_t>(tid) * hv + h] = sp * ssm_a[h];
        beta[static_cast<size_t>(tid) * hv + h] = 1.0f / (1.0f + expf(-b_val));
    }
}

}  // namespace

void mix_swiglu_fwht128_batch_f32(
    const float* d_gate, const float* d_up, float* d_out_rot, int T, int K, void* stream) {
    if (!d_gate || !d_up || !d_out_rot || T <= 0 || K <= 0 || (K % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_swiglu_fwht128_batch_f32_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_gate, d_up, d_out_rot, K);
}

void mix_swiglu_fwht128_batch_f16(
    const float* d_gate, const float* d_up, uint16_t* d_out_rot_f16, int T, int K, void* stream) {
    if (!d_gate || !d_up || !d_out_rot_f16 || T <= 0 || K <= 0 || (K % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_swiglu_fwht128_batch_f16_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_gate, d_up, d_out_rot_f16, K);
}

void mix_fwht128_batch_to_f16(
    const float* d_x, float* d_x_rot_f32, uint16_t* d_x_rot_f16, int T, int K, void* stream) {
    if (!d_x || !d_x_rot_f16 || T <= 0 || K <= 0 || (K % kBlockK) != 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_fwht128_batch_to_f16_kernel,
        dim3(static_cast<unsigned>(K / kBlockK), static_cast<unsigned>(T)),
        dim3(32), 0, s, d_x, d_x_rot_f32, d_x_rot_f16, K);
}

void mix_gather_rows_f32_to_f16(
    const float* d_src, const int* d_idx, uint16_t* d_dst_f16, int M, int D, void* stream) {
    const int D4 = D >> 2;
    if (!d_src || !d_idx || !d_dst_f16 || M <= 0 || D4 <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    hipLaunchKernelGGL(
        mix_gather_rows_f32_to_f16_kernel,
        dim3(static_cast<unsigned>((D4 + 255) / 256), static_cast<unsigned>(M)),
        dim3(256), 0, s, d_src, d_idx, d_dst_f16, M, D);
}

void mix_gdn_ab_gates_batch_f32(
    const float* d_w_a, const float* d_w_b, const float* d_x,
    const float* d_dt_bias, const float* d_ssm_a,
    float* d_gate, float* d_beta,
    int T, int hv, int K, void* stream) {
    if (!d_w_a || !d_w_b || !d_x || !d_dt_bias || !d_ssm_a || !d_gate || !d_beta || T <= 0 || hv <= 0 || K <= 0) return;
    hipStream_t s = static_cast<hipStream_t>(stream);
    const dim3 grid(static_cast<unsigned>(hv));
    switch (T) {
        case 1: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<1>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 2: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<2>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 3: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<3>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 4: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<4>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        case 5: hipLaunchKernelGGL((mix_gdn_ab_gates_batch_kernel<5>), grid, dim3(128), 0, s, d_w_a, d_w_b, d_x, d_dt_bias, d_ssm_a, d_gate, d_beta, hv, K); break;
        default:
            for (int t0 = 0; t0 < T; t0 += 5) {
                const int k = (T - t0) < 5 ? (T - t0) : 5;
                mix_gdn_ab_gates_batch_f32(
                    d_w_a, d_w_b, d_x + static_cast<size_t>(t0) * K,
                    d_dt_bias, d_ssm_a,
                    d_gate + static_cast<size_t>(t0) * hv,
                    d_beta + static_cast<size_t>(t0) * hv,
                    k, hv, K, stream);
            }
            break;
    }
}

}  // namespace strata::kernels
