#pragma once
// Opt-in Wave 3 Decode moe_dedup_gate_up / moe_dedup_down <= 128 VGPR Split (gfx1101).
//
// Motivation:
//   The baseline moe_dedup_gate_up_batch_kernel<MAX_C> and moe_dedup_down_batch_kernel<MAX_C>
//   instantiate all cnt in {1..MAX_C} x all bitwidths B in {2,3,4} inside ONE kernel
//   (up to 15 dispatch_dedup_bits instantiations) AND allocate smem16 + smem8 simultaneously.
//   On gfx1101 (RDNA 3), this pushes MAX_C=4/5 kernels past 128 VGPRs, dropping occupancy.
//
// Optimization (strictly opt-in via STRATA_MIX_MOE_DEDUP_VGPR128=1, default 0):
//   1. Unify smem16 and smem8 into a shared union (cnt <= 2 and cnt >= 3 are mutually exclusive).
//   2. Split small-count (cnt in {1, 2}) and mid-count (cnt in {3, 4}) into separate
//      template kernels specialized on B in {2, 3, 4} -> 1-2 instantiations per binary
//      instead of 15, keeping live VGPRs <= 128 (4 waves/SIMD) for current & future MoE models.

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "mix_mad1_moe_dedup_vgpr128 requires gfx1101 Wave32");
#endif

template <int NUM_WAVES, int MAX_C>
union alignas(16) MoeDedupSharedUnion {
    float smem16[NUM_WAVES][16][2];
    float smem8[NUM_WAVES][8][MAX_C >= 3 ? MAX_C : 1];
};
static_assert(sizeof(MoeDedupSharedUnion<4, 4>) <= 65536u, "MoeDedupSharedUnion exceeds gfx1101 64 KB/CU LDS");

template <int B, bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
moe_dedup_gate_up_small_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt <= 0 || cnt > 2 || grp.eid < 0) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<4, 2> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 1) {
        const float* x_ptrs[1] = {x_rot + static_cast<size_t>(grp.toks[0]) * n_embd};
        float out_vals[1];
        mix_mad1_chunk_multi_device<B, 4, 16, 1, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
        }
    } else {
        const float* x_ptrs[2] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd};
        float out_vals[2];
        mix_mad1_chunk_multi_device<B, 4, 16, 2, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_embd, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + tid] = out_vals[0];
            d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + tid] = out_vals[1];
        }
    }
}

template <int B, bool USE_DPP = false>
__global__ void __launch_bounds__(128, 4)
moe_dedup_gate_up_mid_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ x_rot,
    float* __restrict__ d_gu,
    int n_out,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt < 3 || cnt > 4 || grp.eid < 0) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<4, 4> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 3) {
        const float* x_ptrs[3] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[2]) * n_embd};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[3];
            mix_mad1_chunk_multi_device<B, 4, 8, 3, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
            }
            if (sub == 0) __syncthreads();
        }
    } else {
        const float* x_ptrs[4] = {
            x_rot + static_cast<size_t>(grp.toks[0]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[1]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[2]) * n_embd,
            x_rot + static_cast<size_t>(grp.toks[3]) * n_embd};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[4];
            mix_mad1_chunk_multi_device<B, 4, 8, 4, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_embd, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_gu[static_cast<size_t>(grp.slots[0]) * n_out + chunk_base + sub * 8 + tid] = out_vals[0];
                d_gu[static_cast<size_t>(grp.slots[1]) * n_out + chunk_base + sub * 8 + tid] = out_vals[1];
                d_gu[static_cast<size_t>(grp.slots[2]) * n_out + chunk_base + sub * 8 + tid] = out_vals[2];
                d_gu[static_cast<size_t>(grp.slots[3]) * n_out + chunk_base + sub * 8 + tid] = out_vals[3];
            }
            if (sub == 0) __syncthreads();
        }
    }
}

template <int B, int NUM_WAVES = 4, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32, 4)
moe_dedup_down_small_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_down_tmp,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt <= 0 || cnt > 2 || grp.eid < 0) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<NUM_WAVES, 2> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 1) {
        const size_t s0 = grp.slots[0];
        const float* x_ptrs[1] = {d_h_rot + s0 * n_ff};
        float out_vals[1];
        mix_mad1_chunk_multi_device<B, NUM_WAVES, 16, 1, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_ff, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_down_tmp[s0 * n_embd + chunk_base + tid] = out_vals[0];
        }
    } else {
        const size_t s0 = grp.slots[0];
        const size_t s1 = grp.slots[1];
        const float* x_ptrs[2] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff};
        float out_vals[2];
        mix_mad1_chunk_multi_device<B, NUM_WAVES, 16, 2, 2, USE_DPP>(
            desc.codes, desc.scale, x_ptrs, chunk_base, n_ff, mad_a, mad_b, smem.smem16, out_vals, tid);
        if (tid < 16) {
            d_down_tmp[s0 * n_embd + chunk_base + tid] = out_vals[0];
            d_down_tmp[s1 * n_embd + chunk_base + tid] = out_vals[1];
        }
    }
}

template <int B, int NUM_WAVES = 4, bool USE_DPP = false>
__global__ void __launch_bounds__(NUM_WAVES * 32, 4)
moe_dedup_down_mid_c_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1DedupPlan* __restrict__ plan,
    const float* __restrict__ d_h_rot,
    float* __restrict__ d_down_tmp,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b) {
    static_assert(B == 2 || B == 3 || B == 4, "B must be 2, 3, or 4");
    const int g = static_cast<int>(blockIdx.y);
    const Mix1DedupGroup grp = plan->groups[g];
    const int cnt = static_cast<int>(grp.count);
    if (cnt < 3 || cnt > 4 || grp.eid < 0) return;

    const Mix1ExpertDesc desc = table[grp.eid];
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    __shared__ MoeDedupSharedUnion<NUM_WAVES, 4> smem;
    const int chunk_base = static_cast<int>(blockIdx.x) * 16;
    const int tid = threadIdx.x;

    if (cnt == 3) {
        const size_t s0 = grp.slots[0];
        const size_t s1 = grp.slots[1];
        const size_t s2 = grp.slots[2];
        const float* x_ptrs[3] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[3];
            mix_mad1_chunk_multi_device<B, NUM_WAVES, 8, 3, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
            }
            if (sub == 0) __syncthreads();
        }
    } else {
        const size_t s0 = grp.slots[0];
        const size_t s1 = grp.slots[1];
        const size_t s2 = grp.slots[2];
        const size_t s3 = grp.slots[3];
        const float* x_ptrs[4] = {d_h_rot + s0 * n_ff, d_h_rot + s1 * n_ff, d_h_rot + s2 * n_ff, d_h_rot + s3 * n_ff};
        for (int sub = 0; sub < 2; ++sub) {
            float out_vals[4];
            mix_mad1_chunk_multi_device<B, NUM_WAVES, 8, 4, 4, USE_DPP>(
                desc.codes, desc.scale, x_ptrs, chunk_base + sub * 8, n_ff, mad_a, mad_b, smem.smem8, out_vals, tid);
            if (tid < 8) {
                d_down_tmp[s0 * n_embd + chunk_base + sub * 8 + tid] = out_vals[0];
                d_down_tmp[s1 * n_embd + chunk_base + sub * 8 + tid] = out_vals[1];
                d_down_tmp[s2 * n_embd + chunk_base + sub * 8 + tid] = out_vals[2];
                d_down_tmp[s3 * n_embd + chunk_base + sub * 8 + tid] = out_vals[3];
            }
            if (sub == 0) __syncthreads();
        }
    }
}

inline bool mix_moe_dedup_vgpr128_enabled() noexcept {
    const char* v = std::getenv("STRATA_MIX_MOE_DEDUP_VGPR128");
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

template <bool USE_DPP>
inline void launch_moe_dedup_gate_up_vgpr128(
    const Mix1ExpertDesc* d_gate_up_table,
    const Mix1DedupPlan* d_plan,
    const float* d_x_rot,
    float* d_gu,
    int T,
    int M,
    int n_gu,
    int n_embd,
    uint32_t mad_a,
    uint32_t mad_b,
    hipStream_t s) {
    if (M <= 0 || n_gu <= 0) return;
    const dim3 grid_gu(static_cast<unsigned>(n_gu / 16), static_cast<unsigned>(M));
    hipLaunchKernelGGL((moe_dedup_gate_up_small_c_kernel<2, USE_DPP>), grid_gu, dim3(128), 0, s,
                       d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
    hipLaunchKernelGGL((moe_dedup_gate_up_small_c_kernel<3, USE_DPP>), grid_gu, dim3(128), 0, s,
                       d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
    hipLaunchKernelGGL((moe_dedup_gate_up_small_c_kernel<4, USE_DPP>), grid_gu, dim3(128), 0, s,
                       d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
    if (T >= 3) {
        hipLaunchKernelGGL((moe_dedup_gate_up_mid_c_kernel<2, USE_DPP>), grid_gu, dim3(128), 0, s,
                           d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        hipLaunchKernelGGL((moe_dedup_gate_up_mid_c_kernel<3, USE_DPP>), grid_gu, dim3(128), 0, s,
                           d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
        hipLaunchKernelGGL((moe_dedup_gate_up_mid_c_kernel<4, USE_DPP>), grid_gu, dim3(128), 0, s,
                           d_gate_up_table, d_plan, d_x_rot, d_gu, n_gu, n_embd, mad_a, mad_b);
    }
}

template <int NUM_WAVES, bool USE_DPP>
inline void launch_moe_dedup_down_vgpr128(
    const Mix1ExpertDesc* d_down_table,
    const Mix1DedupPlan* d_plan,
    const float* d_h_rot,
    float* d_down_tmp,
    int T,
    int M,
    int n_embd,
    int n_ff,
    uint32_t mad_a,
    uint32_t mad_b,
    hipStream_t s) {
    if (M <= 0 || n_embd <= 0) return;
    const dim3 grid_dn(static_cast<unsigned>(n_embd / 16), static_cast<unsigned>(M));
    const dim3 blk(static_cast<unsigned>(NUM_WAVES * 32));
    hipLaunchKernelGGL((moe_dedup_down_small_c_kernel<2, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                       d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
    hipLaunchKernelGGL((moe_dedup_down_small_c_kernel<3, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                       d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
    hipLaunchKernelGGL((moe_dedup_down_small_c_kernel<4, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                       d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
    if (T >= 3) {
        hipLaunchKernelGGL((moe_dedup_down_mid_c_kernel<2, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                           d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
        hipLaunchKernelGGL((moe_dedup_down_mid_c_kernel<3, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                           d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
        hipLaunchKernelGGL((moe_dedup_down_mid_c_kernel<4, NUM_WAVES, USE_DPP>), grid_dn, blk, 0, s,
                           d_down_table, d_plan, d_h_rot, d_down_tmp, n_embd, n_ff, mad_a, mad_b);
    }
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels
