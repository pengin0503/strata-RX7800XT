#pragma once
// Opt-in Wave 4 GPU-Side Prefill MoE Router Histogram + Prefix-Sum + Task Builder.
//
// Motivation:
//   In baseline prefill, every layer x every chunk (40 layers x 32 chunks = 1,280
//   times on 64K prefill) copies p_ridx D2H, calls hipStreamSynchronize(stream)
//   (stalling the entire GPU pipeline), builds exp_cnt/exp_off/gather/tok_slots/tasks
//   on CPU, and copies them back H2D.
//
// Optimization (strictly opt-in via STRATA_MIX_PF_GPU_ROUTE_PLAN=1, default 0):
//   1. Kernel 1 (mix_pf_router_hist_scan_kernel, 1 block of 256 threads):
//      Counts per-expert slot frequencies in LDS, runs an exact exclusive prefix-sum
//      for exp_off[0..E] and task_off[0..E], initializes exp_cur[e] = exp_off[e],
//      and stores total_tasks in device memory — zero CPU sync!
//   2. Kernel 2 (mix_pf_router_scatter_slots_kernel):
//      Assigns each routing slot s in [0, M_slots) its destination index via
//      atomicAdd(&exp_cur[e], 1), writes p_gather[dst], p_tok_slots[s] (or p_scatter_w[dst]),
//      and optional p_slot_eid[dst] directly on GPU.
//   3. Kernel 3 (mix_pf_router_emit_tasks_kernel):
//      Emits Mix1PrefillTask{expert, count, offset} directly on GPU.
//
// Generalizes to any current or future MoE architecture with E <= 256 experts.

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

struct Mix1GpuRouterPlanBuf {
    int32_t* d_exp_cnt = nullptr;    // [E]
    int32_t* d_exp_off = nullptr;    // [E + 1]
    int32_t* d_exp_cur = nullptr;    // [E]
    int32_t* d_task_off = nullptr;   // [E + 1]
    int32_t* d_n_tasks = nullptr;    // [1]
};

__global__ void __launch_bounds__(256)
mix_pf_router_hist_scan_kernel(
    const int32_t* __restrict__ p_ridx,
    int32_t* __restrict__ d_exp_cnt,
    int32_t* __restrict__ d_exp_off,
    int32_t* __restrict__ d_exp_cur,
    int32_t* __restrict__ d_task_off,
    int32_t* __restrict__ d_n_tasks,
    int M_slots,
    int E,
    int moe_tile) {
    __shared__ __align__(16) int32_t s_cnt[256];
    __shared__ __align__(16) int32_t s_off[256];
    __shared__ __align__(16) int32_t s_toff[256];

    const int tid = static_cast<int>(threadIdx.x);
    s_cnt[tid] = 0;
    __syncthreads();

    for (int s = tid; s < M_slots; s += 256) {
        int e = p_ridx[s];
        if (e < 0 || e >= E) continue;
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    const int cnt = (tid < E) ? s_cnt[tid] : 0;
    const int tcnt = (cnt > 0) ? ((cnt + moe_tile - 1) / moe_tile) : 0;
    s_off[tid] = cnt;
    s_toff[tid] = tcnt;
    __syncthreads();

    // Exact inclusive Hillis-Steele scan over 256 lanes in LDS (8 steps).
    for (int stride = 1; stride < 256; stride <<= 1) {
        int32_t v_off = s_off[tid];
        int32_t v_toff = s_toff[tid];
        if (tid >= stride) {
            v_off += s_off[tid - stride];
            v_toff += s_toff[tid - stride];
        }
        __syncthreads();
        s_off[tid] = v_off;
        s_toff[tid] = v_toff;
        __syncthreads();
    }

    if (tid < E) {
        const int excl_off = (tid == 0) ? 0 : s_off[tid - 1];
        const int excl_toff = (tid == 0) ? 0 : s_toff[tid - 1];
        d_exp_cnt[tid] = cnt;
        d_exp_off[tid] = excl_off;
        d_exp_cur[tid] = excl_off;
        d_task_off[tid] = excl_toff;
    }
    if (tid == 0) {
        const int total_slots = (E > 0) ? s_off[E - 1] : 0;
        const int total_tasks = (E > 0) ? s_toff[E - 1] : 0;
        d_exp_off[E] = total_slots;
        d_task_off[E] = total_tasks;
        d_n_tasks[0] = total_tasks;
    }
}

__global__ void __launch_bounds__(256)
mix_pf_router_scatter_slots_kernel(
    const int32_t* __restrict__ p_ridx,
    const float* __restrict__ p_rw,
    int32_t* __restrict__ d_exp_cur,
    int32_t* __restrict__ p_gather,
    int32_t* __restrict__ p_tok_slots,
    float* __restrict__ p_scatter_w,
    int32_t* __restrict__ p_slot_eid,
    int M_slots,
    int E,
    int top_k) {
    const int s = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (s >= M_slots) return;
    int e = p_ridx[s];
    if (e < 0 || e >= E) {
        if (p_tok_slots) p_tok_slots[s] = -1;
        return;
    }
    const int dst = atomicAdd(&d_exp_cur[e], 1);
    p_gather[dst] = s / top_k;
    if (p_tok_slots) p_tok_slots[s] = dst;
    if (p_scatter_w && p_rw) p_scatter_w[dst] = p_rw[s];
    if (p_slot_eid) p_slot_eid[dst] = e;
}

__global__ void __launch_bounds__(256)
mix_pf_router_emit_tasks_kernel(
    const int32_t* __restrict__ d_exp_cnt,
    const int32_t* __restrict__ d_exp_off,
    const int32_t* __restrict__ d_task_off,
    Mix1PrefillTask* __restrict__ p_tasks,
    int E,
    int moe_tile) {
    const int e = static_cast<int>(threadIdx.x);
    if (e >= E) return;
    const int cnt = d_exp_cnt[e];
    if (cnt <= 0) return;
    const int eo = d_exp_off[e];
    int out_idx = d_task_off[e];
    for (int t0 = 0; t0 < cnt; t0 += moe_tile) {
        Mix1PrefillTask tk{};
        tk.expert = static_cast<uint16_t>(e);
        tk.count = static_cast<uint16_t>((cnt - t0 < moe_tile) ? (cnt - t0) : moe_tile);
        tk.offset = eo + t0;
        p_tasks[out_idx++] = tk;
    }
}

inline bool mix_pf_gpu_route_plan_enabled() noexcept {
    const char* v = std::getenv("STRATA_MIX_PF_GPU_ROUTE_PLAN");
    return v && v[0] == '1' && v[1] == '\0';
}

/// Launches the 3-kernel GPU routing plan pipeline on stream `s` using a single flat
/// device buffer `d_plan_buf` of at least (4 * E + 3) int32 elements:
///   d_plan_buf[0]              -> d_n_tasks  [1]
///   d_plan_buf[1 .. E]         -> d_exp_cnt  [E]
///   d_plan_buf[1+E .. 1+2E]    -> d_exp_off  [E + 1]
///   d_plan_buf[2+2E .. 1+3E]   -> d_exp_cur  [E]
///   d_plan_buf[2+3E .. 2+4E]   -> d_task_off [E + 1]
inline void launch_mix_pf_router_build_plan_gpu(
    const int32_t* p_ridx,
    const float* p_rw,
    int32_t* d_plan_buf,
    int32_t* p_gather,
    int32_t* p_tok_slots,
    float* p_scatter_w,
    int32_t* p_slot_eid,
    Mix1PrefillTask* p_tasks,
    int M_slots,
    int E,
    int top_k,
    int moe_tile,
    hipStream_t s) {
    if (E <= 0 || E > 256 || M_slots < 0 || top_k <= 0 || moe_tile <= 0 ||
        !p_ridx || !d_plan_buf || !p_gather || !p_tasks) return;
    int32_t* d_n_tasks  = d_plan_buf;
    int32_t* d_exp_cnt  = d_plan_buf + 1;
    int32_t* d_exp_off  = d_exp_cnt + E;
    int32_t* d_exp_cur  = d_exp_off + (E + 1);
    int32_t* d_task_off = d_exp_cur + E;

    hipLaunchKernelGGL(
        mix_pf_router_hist_scan_kernel,
        dim3(1), dim3(256), 0, s,
        p_ridx, d_exp_cnt, d_exp_off, d_exp_cur, d_task_off, d_n_tasks,
        M_slots, E, moe_tile);

    const unsigned scatter_blocks = static_cast<unsigned>((M_slots + 255) / 256);
    if (scatter_blocks > 0) {
        hipLaunchKernelGGL(
            mix_pf_router_scatter_slots_kernel,
            dim3(scatter_blocks), dim3(256), 0, s,
            p_ridx, p_rw, d_exp_cur, p_gather, p_tok_slots, p_scatter_w, p_slot_eid,
            M_slots, E, top_k);
    }

    hipLaunchKernelGGL(
        mix_pf_router_emit_tasks_kernel,
        dim3(1), dim3(256), 0, s,
        d_exp_cnt, d_exp_off, d_task_off, p_tasks,
        E, moe_tile);
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels
