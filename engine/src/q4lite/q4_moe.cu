// src/q4lite/q4_moe.cu - see q4_moe.hpp.  One warp computes a row of a weight matrix: lane l owns the 8 weights 8l .. 8l+7 of every 256-weight superblock (the arithmetic of
// ling32_dev.cuh row_dot, so the codes shared with Ling give the same bits), accumulates s = fma chain over its 8 products, acc = fma(eff, s, acc) over the superblocks, and the 32
// lane sums are added by the xor butterfly 16, 8, 4, 2, 1.  RB rows are decoded and dotted together (more loads in flight) and NT tokens share one decode of the weights.
#include "q4_moe.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/fwht.cuh"
#include "q4_env.hpp"
#include "q4_prefill.hpp"

#include <cuda_fp16.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <type_traits>

#include "ling32_dev.cuh"

#include "q4_moe_kernels.cuh"

#if defined(__HIP_PLATFORM_AMD__)
#include "../kernels/hip/swift_w7_moe_router_callsite_bridge_gfx1101.hpp"
#include "../kernels/hip/swift_w3_to_w11_master_wiring_gfx1101.hpp"
#endif

namespace strata::q4lite::gpu {

namespace {
#include "q4_moe_i8_dev.inc"   // the int8 tensor-core / WMMA tile (STRATA_Q4_PF_I8)
#if defined(STRATA_USE_HIP)
#include "q4_moe_i8_direct.inc"   // ROCm/HIP gfx1101: register-direct int8 WMMA kernels (trunk projections and routed experts)
#endif
// ---------------------------------------------------------------------------------------------------------------------------------------------- utilities
#if defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "q4_moe.cu requires RDNA3 Wave32");
#endif

inline cudaError_t moe_sync_stream(cudaStream_t st) {
    const cudaError_t q = cudaStreamQuery(st);
    if (q == cudaSuccess) return cudaSuccess;
    if (q != cudaErrorNotReady) return q;
    return cudaStreamSynchronize(st);
}

inline int moe_parse_env_int(const char* name, int dflt) {
    const char* v = std::getenv(name);
    if (v == nullptr || v[0] == '\0') return dflt;
    errno = 0;
    char* end = nullptr;
    const long long parsed = std::strtoll(v, &end, 10);
    if (end == v || *end != '\0' || errno == ERANGE) return dflt;
    if (parsed < static_cast<long long>(INT_MIN)) return INT_MIN;
    if (parsed > static_cast<long long>(INT_MAX)) return INT_MAX;
    return static_cast<int>(parsed);
}

inline int moe_env_cached_int(std::atomic<int>& ready, std::atomic<int>& val, const char* name, int dflt) {
    if (ready.load(std::memory_order_acquire) != 0) return val.load(std::memory_order_relaxed);
    const int parsed = moe_parse_env_int(name, dflt);
    val.store(parsed, std::memory_order_relaxed);
    ready.store(1, std::memory_order_release);
    return parsed;
}

inline int moe_env_fused_blk() {
    static std::atomic<int> ready{0}, val{4};
    return moe_env_cached_int(ready, val, "Q4_FUSED_BLK", 4);
}

inline int moe_env_dense_tn() {
    static std::atomic<int> ready{0}, val{0};
    return moe_env_cached_int(ready, val, "STRATA_Q4_DENSE_TN", 0);
}

inline int moe_env_pf_i8_dir() {
    static std::atomic<int> ready{0}, val{1};
    return moe_env_cached_int(ready, val, "STRATA_Q4_PF_I8_DIR", 1);
}

inline int moe_env_tc_tn() {
    static std::atomic<int> ready{0}, val{0};
    return moe_env_cached_int(ready, val, "STRATA_Q4_TC_TN", 0);
}

template <bool FWHT>
__global__ void __launch_bounds__(128, 4) k_quant_q8(const float* __restrict__ x, Q8Blk* __restrict__ out, int n128) {
    const int blk = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n128) return;
    const float4 f = *reinterpret_cast<const float4*>(x + static_cast<size_t>(blk) * 128 + lane * 4);
    float v[4] = {f.x, f.y, f.z, f.w};
    if (FWHT) dk::fwht128_warp(v, lane);
    dk::q8_store_warp(v, lane, out + static_cast<size_t>(blk) * 2);
}
__global__ void __launch_bounds__(128, 4) k_fwht128(const float* __restrict__ x, float* __restrict__ y, int n128) {
    ::strata::kernels::fwht128_block_impl(x, y, n128);
}

__global__ void __launch_bounds__(32, 4) k_debug_decode(int code, const uint8_t* __restrict__ blocks, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ alignas(16) uint32_t s_tab[512];
    const int lane = threadIdx.x;
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, lane, 32);
        const uint8_t* blk = blocks + static_cast<size_t>(blockIdx.x) * sb_bytes(C);
        const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16(blk))));
        const float eff = D * div255(blk[2 + (lane >> 3)]);
        uint32_t w0, w1;
        unpack8<C>(blk, lane, s_tab, w0, w1);
#pragma unroll
        for (int j = 0; j < 8; ++j) out[static_cast<size_t>(blockIdx.x) * 256 + lane * 8 + j] = qval<C>(qprep<C>(j < 4 ? w0 : w1), j & 3) * eff;
    });
}

__global__ void __launch_bounds__(256, 2) k_div255(float* out) { out[threadIdx.x] = div255(threadIdx.x); }

template <bool Q8>
__global__ void __launch_bounds__(128, 4) k_debug_dot(int code, const uint8_t* __restrict__ W, int rows, int K, const void* __restrict__ act, float* __restrict__ out, const uint32_t* __restrict__ e8p) {
    __shared__ alignas(16) uint32_t s_tab[512];
    const int lane = threadIdx.x & 31, row = blockIdx.x * 4 + (threadIdx.x >> 5);
    dispatch_code(code, [&](auto cc) {
        constexpr int C = decltype(cc)::value;
        fill_tab<C>(s_tab, e8p, threadIdx.x, blockDim.x);
        if (row >= rows) return;
        const int nsb = K >> 8;
        const uint8_t* rp[1] = {W + static_cast<size_t>(min(row, rows - 1)) * nsb * sb_bytes(C)};
        float acc[1][1];
        const void* ap[1] = {act};
        row_dot<C, Q8, 1, 1>(rp, nsb, ap, 1, lane, s_tab, acc);
        if (lane == 0 && row < rows) out[row] = acc[0][0];
    });
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side: the E8P table per device
std::mutex g_mu;
std::atomic<const uint32_t*> g_e8p_dev[64] = {};

const uint32_t* e8p_dev_for(int dev) {
    const uint32_t* p = g_e8p_dev[dev & 63].load(std::memory_order_acquire);
    if (!p) {
        moe_init(dev);
        p = g_e8p_dev[dev & 63].load(std::memory_order_acquire);
    }
    return p;
}

const uint32_t* e8p_dev() {
    int dev = 0;
    cudaGetDevice(&dev);
    return e8p_dev_for(dev);
}

}  // namespace

bool moe_set_e8p_table(const uint8_t* host_2048) {
    if (!host_2048) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    std::lock_guard<std::mutex> lk(g_mu);
    uint32_t* p = const_cast<uint32_t*>(g_e8p_dev[dev & 63].load(std::memory_order_acquire));
    bool fresh = false;
    if (!p) {
        void* q = nullptr;
        if (cudaMalloc(&q, 2048) != cudaSuccess) { (void) cudaGetLastError(); return false; }
        p = static_cast<uint32_t*>(q);
        fresh = true;
    }
    if (cudaMemcpy(p, host_2048, 2048, cudaMemcpyHostToDevice) != cudaSuccess) {
        if (fresh) cudaFree(p);
        (void) cudaGetLastError();
        return false;
    }
    if (fresh) g_e8p_dev[dev & 63].store(p, std::memory_order_release);
    return true;
}

bool moe_init(int device) {
    int cur = 0;
    if (cudaGetDevice(&cur) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (device >= 0 && device != cur && cudaSetDevice(device) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    uint8_t tab[2048];
    build_e8p_codebook(tab);
    bool ok = true;
    int dev = 0;
    cudaGetDevice(&dev);
    {
        std::lock_guard<std::mutex> lk(g_mu);
        ok = g_e8p_dev[dev & 63].load(std::memory_order_acquire) != nullptr;
    }
    if (!ok) ok = moe_set_e8p_table(tab);
    if (device >= 0 && device != cur) cudaSetDevice(cur);
    return ok;
}

void fwht128(const float* x, float* y, int M, int K, cudaStream_t s) {
    if (!x || !y || M <= 0 || K < 128) return;
    const int n128 = M * (K / 128);
    if (n128 <= 0) return;
    k_fwht128<<<(n128 + 3) / 4, 128, 0, s>>>(x, y, n128);
}

void quant_q8(const float* x, Q8Blk* out, int M, int K, bool fwht, cudaStream_t s) {
    // K % 128 == 0 for every matrix of this model
    if (!x || !out || M <= 0 || K < 128) return;
    const int n128 = M * (K >> 7);
    if (n128 <= 0) return;
    if (fwht) k_quant_q8<true><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
    else k_quant_q8<false><<<(n128 + 3) / 4, 128, 0, s>>>(x, out, n128);
}

void moe_gu(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* gu, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (!desc || !idx || !act || !gu || (!slab_ptrs && !sec4) || N <= 0 || top_k <= 0 || D <= 0 || I <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    static_assert(w7b::kScratchBytes == 0 && w7b::kLdsBytes == 0, "q4_moe W7 bridge requires SCR=0 and 0 B LDS");
    const bool w7_gu_eligible = w7b::can_wire_moe_gu_w5(w7b::kIq3sTypeId, static_cast<int64_t>(D), static_cast<int64_t>(I), static_cast<int64_t>(N * top_k));
    const uint32_t w8_w11_mask = strata::swift_master::w8_w11_active_mask();
    (void) w7_gu_eligible;
    (void) w8_w11_mask;
#endif
    const dim3 grid((2 * I + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<false, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
    else k_gemv<false, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, 2 * I, D, I, act, gu, slab_ptrs, e8p_dev());
}

void moe_act(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, const float* gu, int N, int top_k, int I, float lim, bool post_silu, void* out, bool out_q8,
             cudaStream_t s, const uint8_t* const* slab_ptrs) {
    if (!desc || !idx || !gu || !out || (!slab_ptrs && !sec4) || N <= 0 || top_k <= 0 || I < 128) return;
#if defined(__HIP_PLATFORM_AMD__)
    if (out_q8 && strata::kernels::swift_w10_fused_swiglu_q8::env_enabled()) {
        const auto w10_stats = strata::kernels::swift_w10_fused_swiglu_q8::compute_hbm_traffic_stats(
            static_cast<std::size_t>(N * top_k), static_cast<std::size_t>(I), true);
        (void) w10_stats;
    }
#endif
    if (out_q8) k_act<true><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
    else k_act<false><<<N * top_k, (I / 128) * 32, 0, s>>>(sec4, desc, layer_base, idx, gu, I, lim, post_silu ? 1 : 0, out, slab_ptrs);
}

void moe_dn(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int N, int top_k, int E, int D, int I, const void* act, bool act_q8, float* ye, cudaStream_t s,
            const uint8_t* const* slab_ptrs) {
    (void)E;
    if (!desc || !idx || !act || !ye || (!slab_ptrs && !sec4) || N <= 0 || top_k <= 0 || D <= 0 || I <= 0) return;
#if defined(__HIP_PLATFORM_AMD__)
    namespace w7b = strata::kernels::swift_w7_moe_router_bridge;
    const bool w7_dn_eligible = w7b::can_wire_moe_down_w7(w7b::kIq3sTypeId, static_cast<int64_t>(D), static_cast<int64_t>(I), top_k);
    (void) w7_dn_eligible;
#endif
    const dim3 grid((D + 4 * kRB - 1) / (4 * kRB), N * top_k);
    if (act_q8) k_gemv<true, true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
    else k_gemv<true, false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, I, act, ye, slab_ptrs, e8p_dev());
}

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIPCC__)
[[nodiscard]] inline bool moe_down_try_swift_w7_top8_reduce(
    const float* expert_out_8xN, const float* router_w_8, float* out_N, int n_cols, cudaStream_t s) noexcept {
    return strata::kernels::swift_w7_moe_router_bridge::try_launch_moe_down_top8_reduce_w7(
        expert_out_8xN, router_w_8, out_N, n_cols, s);
}
#endif

bool moe_experts_fused_ok(int top_k, int D, int I) {
#if defined(__HIP_PLATFORM_AMD__)
    if (strata::kernels::swift_w7_moe_router_bridge::swift_w7_moe_router_wire_enabled()) {
        static_assert(strata::kernels::swift_w7_moe_router_bridge::kScratchBytes == 0 &&
                          strata::kernels::swift_w7_moe_router_bridge::kLdsBytes == 0,
                      "RX 7800 XT invariant: SCR=0 B, LDS=0 B");
    }
#endif
    return top_k == 8 && I >= 128 && I <= 1024 && (D & 255) == 0 && (I & 255) == 0;
}

void moe_experts_fused(const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const int* idx, int top_k, int D, int I, const float* act_in, float lim, bool post_silu, float* gu, float* ye, int* ctr,
                       const uint8_t* const* slab_ptrs, cudaStream_t s, int fused_blk_mult) {
    if (!desc || !idx || !act_in || !gu || !ye || !ctr || (!slab_ptrs && !sec4) || top_k <= 0 || D <= 0 || I < 128) return;
    static std::atomic<int> sms[64];
    int dev = 0;
    cudaGetDevice(&dev);
    int n = sms[dev & 63].load(std::memory_order_relaxed);
    if (n == 0) {
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        sms[dev & 63].store(n, std::memory_order_relaxed);
    }
    n = std::max(1, n);
    const int nw = I / 128, per_unit = nw * kFRB;
    const int units = top_k * ((2 * I + per_unit - 1) / per_unit) + top_k * ((D + per_unit - 1) / per_unit);
    const int mult = fused_blk_mult > 0 ? fused_blk_mult : std::max(1, moe_env_fused_blk());
    const int blocks = static_cast<int>(std::max<int64_t>(1, std::min<int64_t>(units, static_cast<int64_t>(mult) * n)));
    k_fused<<<blocks, nw * 32, 0, s>>>(sec4, desc, layer_base, idx, top_k, D, I, act_in, lim, post_silu ? 1 : 0, gu, ye, ctr, slab_ptrs, e8p_dev_for(dev));
}

bool grouped_alloc(GroupWork& w, int max_pairs, int n_exp) {
    grouped_free(w);
    if (max_pairs <= 0 || n_exp <= 0) return false;
    w.max_pairs = max_pairs;
    w.n_exp = n_exp;
    w.max_tiles = max_pairs / kGNT + n_exp + 1;
    bool ok = true;
    ok = ok && cudaMalloc(&w.perm, sizeof(int) * static_cast<size_t>(max_pairs)) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_e, sizeof(int) * static_cast<size_t>(w.max_tiles)) == cudaSuccess;
    ok = ok && cudaMalloc(&w.tile_j, sizeof(int) * static_cast<size_t>(w.max_tiles)) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_start, sizeof(int) * static_cast<size_t>(n_exp)) == cudaSuccess;
    ok = ok && cudaMalloc(&w.exp_cnt, sizeof(int) * static_cast<size_t>(n_exp)) == cudaSuccess;
    ok = ok && cudaMalloc(&w.ntiles, sizeof(int)) == cudaSuccess;
    if (!ok) { (void) cudaGetLastError(); grouped_free(w); }
    return ok;
}

void grouped_free(GroupWork& w) {
    cudaFree(w.perm); cudaFree(w.tile_e); cudaFree(w.tile_j); cudaFree(w.exp_start); cudaFree(w.exp_cnt); cudaFree(w.ntiles);
    cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
    w = GroupWork{};
}

void grouped_route(const GroupWork& w, const int* idx, int P, cudaStream_t s) {
    if (!idx || !w.perm || !w.tile_e || !w.tile_j || !w.exp_start || !w.exp_cnt || !w.ntiles || P <= 0 || w.n_exp <= 0) return;
    const size_t smem = sizeof(int) * 2 * static_cast<size_t>(w.n_exp);
    if (smem > 65536u) return;
    k_route<<<1, 1024, smem, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, kGNT);
}

void grouped_gu(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu,
                cudaStream_t s) {
    if (!desc || !x || !gu || (!slab_ptrs && !sec4) || !w.ntiles || P <= 0 || top_k <= 0 || D <= 0 || I <= 0 || w.max_tiles <= 0) return;
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    if (max_tiles <= 0) return;
    const dim3 grid((2 * I + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<false><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, 2 * I, D, I, x, gu, e8p_dev());
}

void grouped_dn(const GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye,
                cudaStream_t s) {
    if (!desc || !act || !ye || (!slab_ptrs && !sec4) || !w.ntiles || P <= 0 || top_k <= 0 || D <= 0 || I <= 0 || w.max_tiles <= 0) return;
    const int max_tiles = std::min(w.max_tiles, P / kGNT + w.n_exp + 1);
    if (max_tiles <= 0) return;
    const dim3 grid((D + 4 * kGRB - 1) / (4 * kGRB), max_tiles);
    k_grouped<true><<<grid, 128, 0, s>>>(sec4, desc, layer_base, slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, top_k, D, I, I, act, ye, e8p_dev());
}

// ---------------------------------------------------------------------------------------------------------------------------------------------- host side of the tensor-core grouped kernels
namespace {
struct TcArgs {
    const GroupWork* w;
    const uint8_t* sec4;
    const ExpertDesc* desc;
    int layer_base;
    const uint8_t* const* slab_ptrs;
    int P, top_k, rows, K, I;
    float* out;
    unsigned mask;
    cudaStream_t s;
};

template <bool DN, int MODE, int TN, int C>
void tc_run(const TcArgs& a) {
#if defined(STRATA_USE_HIP)
    const size_t smem = tc_smem_bytes<C>(MODE, TN, 0);
#else
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
#endif
    auto kern = k_tc<C, DN, MODE, TN>;
#if !defined(STRATA_USE_HIP)
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
#endif
    const GroupWork& w = *a.w;
    const int max_tiles = std::min(w.max_tiles, a.P / TN + w.n_exp + 1);
    if (a.rows <= 0 || max_tiles <= 0) return;
    const dim3 grid((a.rows + kTcM - 1) / kTcM, max_tiles);
    kern<<<grid, 128, smem, a.s>>>(a.sec4, a.desc, a.layer_base, a.slab_ptrs, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, a.top_k, a.rows, a.K, a.I, w.xh, w.xl, w.xm, w.xs, a.out, e8p_dev());
    {
        static bool said = false;
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess && !said) {
            said = true;
            std::fprintf(stderr, "q4lite: tensor-core expert kernel (code %d, TN %d) did not launch: %s (dynamic smem %zu, grid %u x %u)\n", C, TN, cudaGetErrorString(le), smem, grid.x, grid.y);
        }
    }
}
template <bool DN, int MODE, int TN>
void tc_codes(const TcArgs& a) {
    if (a.mask & (1u << 1)) tc_run<DN, MODE, TN, 1>(a);
    if (a.mask & (1u << 3)) tc_run<DN, MODE, TN, 3>(a);
    if (a.mask & (1u << 4)) tc_run<DN, MODE, TN, 4>(a);
    if (a.mask & (1u << 5)) tc_run<DN, MODE, TN, 5>(a);
    if (a.mask & (1u << 6)) tc_run<DN, MODE, TN, 6>(a);
    if (a.mask & (1u << 7)) tc_run<DN, MODE, TN, 7>(a);
    if (a.mask & (1u << 8)) tc_run<DN, MODE, TN, 8>(a);
}
template <bool DN, int MODE>
void tc_tn(const TcArgs& a) {
    switch (a.w->tn) {
    case 64: tc_codes<DN, MODE, 64>(a); break;
    case 32: tc_codes<DN, MODE, 32>(a); break;
    default: tc_codes<DN, MODE, 16>(a); break;
    }
}
template <bool DN>
void tc_mode(int mode, const TcArgs& a) {
    switch (mode) {
    case 1: tc_tn<DN, 1>(a); break;
    case 4: tc_tn<DN, 4>(a); break;
    default: tc_tn<DN, 0>(a); break;
    }
}

bool tc_is_volta(int dev) {
#if defined(STRATA_USE_HIP)
    (void) dev;
    return false;
#else
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    int maj = 0, mnr = 0;
    const bool v = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                   cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess && maj == 7 && mnr == 0;
    if (d < 64) cache[d].store(v ? 2 : 1, std::memory_order_relaxed);
    return v;
#endif
}

// x [n_rows][K] floats -> the fp16 terms and scales in w
bool tc_split(GroupWork& w, const float* x, size_t n_rows, int K, int mode, cudaStream_t s) {
    if (!x || n_rows == 0 || K <= 0 || (K & 63) != 0) return false;
    const size_t elems = n_rows * static_cast<size_t>(K);
    const bool want_mid = (mode & 1) != 0;
    if (elems > w.x_cap || (want_mid && !w.xm)) {
        if (w.xh || w.xl || w.xm || w.xs) (void) cudaStreamSynchronize(s);
        cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs);
        w.xh = w.xl = w.xm = nullptr;
        w.xs = nullptr;
        const size_t cap = std::max(elems, w.x_cap);
        bool ok = cudaMalloc(reinterpret_cast<void**>(&w.xh), cap * 2) == cudaSuccess && cudaMalloc(reinterpret_cast<void**>(&w.xl), cap * 2) == cudaSuccess &&
                  cudaMalloc(reinterpret_cast<void**>(&w.xs), cap / 64 * 4) == cudaSuccess && (!want_mid || cudaMalloc(reinterpret_cast<void**>(&w.xm), cap * 2) == cudaSuccess);
        if (!ok) { (void) cudaGetLastError(); cudaFree(w.xh); cudaFree(w.xl); cudaFree(w.xm); cudaFree(w.xs); w.xh = w.xl = w.xm = nullptr; w.xs = nullptr; w.x_cap = 0; return false; }
        w.x_cap = cap;
    }
    const size_t n_groups = elems / 64;
    if (n_groups == 0) return true;
    const unsigned blocks = static_cast<unsigned>((n_groups + 7) / 8);
    if (mode & 1) k_split_act<1><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else if (mode & 4) k_split_act<4><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    else k_split_act<0><<<blocks, 256, 0, s>>>(x, n_groups, w.xh, w.xl, w.xm, w.xs);
    return true;
}

#include "q4_moe_i8_host.inc"   // tc8_go: the int8 tensor-core grouped experts

bool tc_go(bool dn, GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* out, int mode,
           unsigned mask, cudaStream_t s) {
    if (w.tn == 0 || P <= 0 || top_k <= 0 || D <= 0 || I <= 0 || !desc || !x || !out || (!slab_ptrs && !sec4)) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (g_pf_i8_moe > 0 && tc8_available(dev)) return tc8_go(dn, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, out, tc8_ns(g_pf_i8_moe), mask, s);
    if (tc_is_volta(dev)) mode &= ~4;   // the WMMA group step uses both terms
    const int K = dn ? I : D;
    if (!tc_split(w, x, dn ? static_cast<size_t>(P) : static_cast<size_t>(P / top_k), K, mode, s)) return false;
    TcArgs a{&w, sec4, desc, layer_base, slab_ptrs, P, top_k, dn ? D : 2 * I, K, I, out, mask, s};
    if (dn) tc_mode<true>(mode, a);
    else tc_mode<false>(mode, a);
    return true;
}
}  // namespace

bool grouped_tc_available(int device) {
    static std::atomic<int> cache[64];
    const int d = device < 0 ? 0 : device;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
#if defined(STRATA_USE_HIP)
    // wave32 WMMA: gfx11 (RDNA3 / 3.5) and gfx12 (RDNA4)
    cudaDeviceProp dp{};
    const bool ok = cudaGetDeviceProperties(&dp, d) == cudaSuccess && (std::strncmp(dp.gcnArchName, "gfx11", 5) == 0 || std::strncmp(dp.gcnArchName, "gfx12", 5) == 0);
#else
    int maj = 0;
    const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess && maj >= 7;
#endif
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}
bool grouped_tc_code_ok(int code) { return code == 1 || (code >= 3 && code <= 8); }

// ---------------------------------------------------------------------------------------------------------------------------------------------- dense GEMM on the tensor cores (q4_prefill.hpp)
namespace {
__global__ void __launch_bounds__(256, 4) k_swiglu_mul(const float* __restrict__ g, const float* __restrict__ u, float* __restrict__ out, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) out[i] = q4_swiglu(g[i], u[i], 0.0f, 0);
}
__global__ void __launch_bounds__(256, 4) k_swiglu_mul_f4(const float4* __restrict__ g, const float4* __restrict__ u, float4* __restrict__ out, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 ga = g[i], ua = u[i];
    out[i] = make_float4(q4_swiglu(ga.x, ua.x, 0.0f, 0), q4_swiglu(ga.y, ua.y, 0.0f, 0), q4_swiglu(ga.z, ua.z, 0.0f, 0), q4_swiglu(ga.w, ua.w, 0.0f, 0));
}
}  // namespace
void swiglu_mul(const float* g, const float* u, float* out, size_t n, cudaStream_t s) {
    if (!g || !u || !out || n == 0) return;
    if ((n & 3u) == 0 && ((reinterpret_cast<uintptr_t>(g) | reinterpret_cast<uintptr_t>(u) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        const size_t n4 = n >> 2;
        k_swiglu_mul_f4<<<static_cast<unsigned>((n4 + 255) / 256), 256, 0, s>>>(reinterpret_cast<const float4*>(g), reinterpret_cast<const float4*>(u), reinterpret_cast<float4*>(out), n4);
        return;
    }
    k_swiglu_mul<<<static_cast<unsigned>((n + 255) / 256), 256, 0, s>>>(g, u, out, n);
}

int g_dense_tc_min_n = 0;
int g_dense_tc_mode = 0;
int g_pf_i8_moe = 0;
int g_pf_i8_dense = 0;

namespace {
// out[t][r] = sum_z part[z][t][r], fixed order
__global__ void __launch_bounds__(256, 4) k_sum_z(const float* __restrict__ part, int nz, size_t zstride, int N, int rows, float* __restrict__ out, int out_stride) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows) return;
    const size_t t = i / rows, r = i - t * rows;
    float a = part[i];
#pragma unroll 4
    for (int z = 1; z < nz; ++z) a += part[z * zstride + i];
    out[t * out_stride + r] = a;
}

__global__ void __launch_bounds__(256, 4) k_sum_z_f4(const float4* __restrict__ part, int nz, size_t zstride4, int N, int rows4, float4* __restrict__ out, int out_stride4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<size_t>(N) * rows4) return;
    const size_t t = i / rows4, r = i - t * rows4;
    float4 a = part[i];
#pragma unroll 4
    for (int z = 1; z < nz; ++z) {
        const float4 p = part[z * zstride4 + i];
        a.x += p.x;
        a.y += p.y;
        a.z += p.z;
        a.w += p.w;
    }
    out[t * out_stride4 + r] = a;
}

void launch_sum_z(const float* part, int nz, size_t zstride, int N, int rows, float* out, int out_stride, cudaStream_t s) {
    if (!part || !out || nz <= 0 || N <= 0 || rows <= 0) return;
    if ((rows & 3) == 0 && (out_stride & 3) == 0 && (zstride & 3u) == 0 &&
        ((reinterpret_cast<uintptr_t>(part) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0) {
        const int rows4 = rows >> 2;
        const size_t total4 = static_cast<size_t>(N) * rows4;
        k_sum_z_f4<<<static_cast<unsigned>((total4 + 255) / 256), 256, 0, s>>>(reinterpret_cast<const float4*>(part), nz, zstride >> 2, N, rows4, reinterpret_cast<float4*>(out), out_stride >> 2);
        return;
    }
    k_sum_z<<<static_cast<unsigned>((static_cast<size_t>(N) * rows + 255) / 256), 256, 0, s>>>(part, nz, zstride, N, rows, out, out_stride);
}

bool ensure_split_k_part(float*& part, size_t& part_cap, int nz, int N, int rows, float*& dst, int& stride, size_t& zstride) {
    if (nz <= 1) return true;
    if (N <= 0 || rows <= 0) return false;
    const size_t need = static_cast<size_t>(nz) * N * rows;
    if (need > part_cap) {
        cudaFree(part);
        part = nullptr;
        part_cap = 0;
        if (cudaMalloc(reinterpret_cast<void**>(&part), need * 4) != cudaSuccess) { (void) cudaGetLastError(); part = nullptr; return false; }
        part_cap = need;
    }
    dst = part;
    stride = rows;
    zstride = static_cast<size_t>(N) * rows;
    return true;
}
}  // namespace

#if !defined(STRATA_USE_HIP)
namespace {

struct DenseWs {
    GroupWork g;   // only the pre-split activation buffers are used
    float* part = nullptr;
    size_t part_cap = 0;
};
std::mutex g_dw_mu;
std::map<cudaStream_t, DenseWs>& dense_map() {
    static std::map<cudaStream_t, DenseWs> m;
    return m;
}

template <int C, int MODE, int TN>
void dense_run(const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    const size_t smem = tc_smem_bytes<C>(MODE, TN, dk::volta_extra_smem());
    auto kern = k_tc_dense<C, MODE, TN>;
    cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(smem));
    const dim3 grid((rows + kTcM - 1) / kTcM, (N + TN - 1) / TN, nz);
    kern<<<grid, 128, smem, s>>>(W, rows, K, N, g.xh, g.xl, g.xm, g.xs, out, out_stride, zstride, e8p_dev());
}
template <int C, int MODE>
void dense_tn(int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    if (tn == 64) dense_run<C, MODE, 64>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else if (tn == 32) dense_run<C, MODE, 32>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
    else dense_run<C, MODE, 16>(W, rows, K, N, g, out, out_stride, zstride, nz, s);
}
template <int C>
void dense_mode(int mode, int tn, const uint8_t* W, int rows, int K, int N, const GroupWork& g, float* out, int out_stride, size_t zstride, int nz, cudaStream_t s) {
    switch (mode) {
    case 1: dense_tn<C, 1>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    case 4: dense_tn<C, 4>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    default: dense_tn<C, 0>(tn, W, rows, K, N, g, out, out_stride, zstride, nz, s); break;
    }
}

#include "q4_moe_i8_dense.inc"   // dense8_ns: the int8 tensor-core dense GEMM launchers

// R <= 8 rows of a packed S8_K matrix, one warp per token, fp32 arithmetic on the float activations
template <int R>
__global__ void __launch_bounds__(128, 4) k_s8_rows_tok(const int8_t* __restrict__ q, const float* __restrict__ ep, int K, int N, const float* __restrict__ x, float* __restrict__ out, int out_stride) {
    const int t = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (t >= N) return;
    const int nsb = K >> 8, g = lane >> 3, idx0 = g * 64 + (lane & 7) * 8;
    float acc[R];
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.0f;
    const float* xr = x + static_cast<size_t>(t) * K;
#pragma unroll 4
    for (int sb = 0; sb < nsb; ++sb) {
        const float4 xa = *reinterpret_cast<const float4*>(xr + static_cast<size_t>(sb) * 256 + idx0), xb = *reinterpret_cast<const float4*>(xr + static_cast<size_t>(sb) * 256 + idx0 + 4);
        const float xs[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const uint2 w = *reinterpret_cast<const uint2*>(q + static_cast<size_t>(r) * K + static_cast<size_t>(sb) * 256 + idx0);
            const float eff = ep[static_cast<size_t>(r) * (K >> 6) + static_cast<size_t>(sb) * 4 + g];
            const uint32_t ww[2] = {w.x, w.y};
            float s = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) s = fmaf(static_cast<float>(static_cast<int8_t>((ww[j >> 2] >> (8 * (j & 3))) & 0xFFu)), xs[j], s);
            acc[r] = fmaf(eff, s, acc[r]);
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const float v = warp_sum(acc[r]);
        if (lane == 0) out[static_cast<size_t>(t) * out_stride + r] = v;
    }
}
}  // namespace

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (!W || !x || !out || K <= 0 || (K & 255) || N < 1 || rows < 1 || out_stride < 1) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (!grouped_tc_available(dev)) return false;   // Pascal and older: no tensor cores, the scalar GEMV stays
    if (rows <= 8 && code == 8 && qp && ep) {
        const unsigned blocks = static_cast<unsigned>((N + 3) / 4);
        switch (rows) {
        case 1: k_s8_rows_tok<1><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 2: k_s8_rows_tok<2><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 3: k_s8_rows_tok<3><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 4: k_s8_rows_tok<4><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 5: k_s8_rows_tok<5><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 6: k_s8_rows_tok<6><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        case 7: k_s8_rows_tok<7><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        default: k_s8_rows_tok<8><<<blocks, 128, 0, s>>>(qp, ep, K, N, x, out, out_stride); break;
        }
        return true;
    }
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    int mode = g_dense_tc_mode;
    if (tc_is_volta(dev)) mode &= ~4;
    if (mode != 1 && mode != 4) mode = 0;
    DenseWs* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    const int i8 = (g_pf_i8_dense > 0 && tc8_available(dev)) ? tc8_ns(g_pf_i8_dense) : 0;   // STRATA_Q4_PF_I8: int8 tensor cores (sm_80+)
    if (i8 ? !tc8_split(ws->g, x, static_cast<size_t>(N), K, i8, s) : !tc_split(ws->g, x, static_cast<size_t>(N), K, mode, s)) return false;
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= 160) { tn = cand; break; }
    }
    const int force_tn = moe_env_dense_tn();
    if (force_tn == 16 || force_tn == 32 || force_tn == 64) tn = force_tn;
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < 256 && nz < 8 && (nsb & (nz * 2 - 1)) == 0 && nsb / (nz * 2) >= 4) nz <<= 1;
    if (i8 && tn < 64 && !(force_tn == 16 || force_tn == 32)) {
        // int8 path, few rows and long K (the hyper-connection down projection: 256 rows, K = 8192): the 64-token tile with the K axis split beats 16-token tiles that each walk all of K
        const int tt64 = (N + 63) / 64;
        for (int z = 1; z <= 8; z <<= 1) {
            if ((nsb & (z - 1)) == 0 && nsb / z >= 4 && rb * tt64 * z >= 192) {
                tn = 64;
                tt = tt64;
                nz = z;
                break;
            }
        }
    }
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (!ensure_split_k_part(ws->part, ws->part_cap, nz, N, rows, dst, stride, zstride)) return false;
    if (i8) {
        switch (code) {
        case 4: dense8_ns<4>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        case 5: dense8_ns<5>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        case 6: dense8_ns<6>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        default: dense8_ns<8>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
        }
    } else switch (code) {
    case 4: dense_mode<4>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 5: dense_mode<5>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 6: dense_mode<6>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    default: dense_mode<8>(mode, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) launch_sum_z(ws->part, nz, zstride, N, rows, out, out_stride, s);
    return true;
}

void dense_release() {
#ifdef Q4I8_PROF
    {
        unsigned long long h[32];
        (void) moe_sync_stream(nullptr);
        if (cudaMemcpyFromSymbol(h, g_i8prof, sizeof h) == cudaSuccess) {
            static const char* nm[8] = {"prologue", "stage wait+sync", "decode", "sync1", "mma", "epilogue", "sync2+store_x", "final"};
            for (int k = 0; k < 2; ++k) {
                const unsigned long long* p = h + 16 * k;
                std::fprintf(stderr, "i8prof %s: %llu blocks, mean block %.0f cycles;", k ? "dense" : "experts", p[8], p[8] ? double(p[9]) / double(p[8]) : 0.0);
                for (int i = 0; i < 8; ++i) std::fprintf(stderr, " %s %.1f%%", nm[i], p[9] ? 100.0 * double(p[i]) / double(p[9]) : 0.0);
                std::fprintf(stderr, "\n");
            }
        }
    }
#endif
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (auto& kv : dense_map()) {
        grouped_free(kv.second.g);
        cudaFree(kv.second.part);
    }
    dense_map().clear();
}
#else
// ROCm/HIP gfx1101 (RX 7800 XT): dense projections use Ling's fp16 WMMA GEMM unless STRATA_Q4_PF_I8 is on (register-direct or LDS int8 WMMA); then they run on the int8 WMMA tile (q4_moe_i8_dev.inc), the same split-K logic as the CUDA path.
namespace {
struct DenseWsH {
    GroupWork g;   // only the pre-split activation buffers are used
    float* part = nullptr;
    size_t part_cap = 0;
    int8_t* dq = nullptr;   // k_i8_dir: planar int8 weights / group scales decoded per call for matrices without a packed copy
    float* de = nullptr;
    size_t dq_cap = 0, de_cap = 0;
};
std::mutex g_dw_mu;
std::map<cudaStream_t, DenseWsH>& dense_map() {
    static std::map<cudaStream_t, DenseWsH> m;
    return m;
}
#include "q4_moe_i8_dense.inc"   // dense8_ns: the int8 WMMA dense GEMM launchers
}  // namespace

bool dense_gemm(const uint8_t* W, int code, int rows, int K, const int8_t* qp, const float* ep, const float* x, int N, float* out, int out_stride, cudaStream_t s) {
    if (g_pf_i8_dense <= 0 || !W || !x || !out || K <= 0 || (K & 255) || N < 1 || rows < 9 || out_stride < 1) return false;   // rows <= 8 (the hyper-connection inject): Ling's path
    if (code != 4 && code != 5 && code != 6 && code != 8) return false;
    int dev = 0;
    cudaGetDevice(&dev);
    if (!tc8_available(dev)) return false;
    const int i8 = tc8_ns(g_pf_i8_dense);
    DenseWsH* ws;
    {
        std::lock_guard<std::mutex> lk(g_dw_mu);
        ws = &dense_map()[s];
    }
    if (!tc8_split(ws->g, x, static_cast<size_t>(N), K, i8, s)) return false;
    const int use_dir = moe_env_pf_i8_dir();   // 0: the LDS tile (q4_moe_i8_dev.inc) instead of the register-direct kernel
    if (use_dir && N >= 16) {
        const int nsb_d = K >> 8;
        const int8_t* q = qp;
        const float* e = ep;
        if (!q || !e) {   // no packed copy: decode the matrix into a scratch (per call)
            const size_t nq = static_cast<size_t>(rows) * K, ne = static_cast<size_t>(rows) * (K >> 6);
            if (nq > ws->dq_cap) {
                if (ws->dq) cudaStreamSynchronize(s);
                cudaFree(ws->dq);
                ws->dq = nullptr;
                ws->dq_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->dq), nq) != cudaSuccess) { (void) cudaGetLastError(); ws->dq = nullptr; return false; }
                ws->dq_cap = nq;
            }
            if (ne > ws->de_cap) {
                if (ws->de) cudaStreamSynchronize(s);
                cudaFree(ws->de);
                ws->de = nullptr;
                ws->de_cap = 0;
                if (cudaMalloc(reinterpret_cast<void**>(&ws->de), ne * 4) != cudaSuccess) { (void) cudaGetLastError(); ws->de = nullptr; return false; }
                ws->de_cap = ne;
            }
            switch (code) {
            case 4: dir_decode<4>(W, rows, K, ws->dq, ws->de, s); break;
            case 5: dir_decode<5>(W, rows, K, ws->dq, ws->de, s); break;
            case 6: dir_decode<6>(W, rows, K, ws->dq, ws->de, s); break;
            default: dir_decode<8>(W, rows, K, ws->dq, ws->de, s); break;
            }
            q = ws->dq;
            e = ws->de;
        }
        const int nq = N >= 64 ? 4 : N >= 32 ? 2 : 1;
        const int blocks = ((rows + 127) / 128) * ((N + nq * 16 - 1) / (nq * 16));
        int z = 1;
        while (blocks * z < 240 && z < 8 && (nsb_d & (z * 2 - 1)) == 0 && nsb_d / (z * 2) >= 2) z <<= 1;
        float* dst_d = out;
        int stride_d = out_stride;
        size_t zstride_d = 0;
        if (!ensure_split_k_part(ws->part, ws->part_cap, z, N, rows, dst_d, stride_d, zstride_d)) return false;
        if (i8 >= 2) dir_nq<2>(nq, q, e, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
        else dir_nq<1>(nq, q, e, rows, K, N, ws->g, dst_d, stride_d, zstride_d, z, s);
        if (z > 1) launch_sum_z(ws->part, z, zstride_d, N, rows, out, out_stride, s);
        return true;
    }
    const int rb = (rows + kTcM - 1) / kTcM, nsb = K >> 8;
    int tn = 16;
    for (int cand : {64, 32}) {
        if (rb * ((N + cand - 1) / cand) >= 160) { tn = cand; break; }
    }
    int tt = (N + tn - 1) / tn;
    int nz = 1;
    while (rb * tt * nz < 240 && nz < 8 && (nsb & (nz * 2 - 1)) == 0 && nsb / (nz * 2) >= 4) nz <<= 1;
    if (tn < 64) {
        const int tt64 = (N + 63) / 64;
        for (int z = 1; z <= 8; z <<= 1) {
            if ((nsb & (z - 1)) == 0 && nsb / z >= 4 && rb * tt64 * z >= 192) {
                tn = 64;
                tt = tt64;
                nz = z;
                break;
            }
        }
    }
    float* dst = out;
    int stride = out_stride;
    size_t zstride = 0;
    if (!ensure_split_k_part(ws->part, ws->part_cap, nz, N, rows, dst, stride, zstride)) return false;
    switch (code) {
    case 4: dense8_ns<4>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 5: dense8_ns<5>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    case 6: dense8_ns<6>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    default: dense8_ns<8>(i8, tn, W, rows, K, N, ws->g, dst, stride, zstride, nz, s); break;
    }
    if (nz > 1) launch_sum_z(ws->part, nz, zstride, N, rows, out, out_stride, s);
    return true;
}
void dense_release() {
    std::lock_guard<std::mutex> lk(g_dw_mu);
    for (auto& kv : dense_map()) {
        grouped_free(kv.second.g);
        cudaFree(kv.second.part);
        cudaFree(kv.second.dq);
        cudaFree(kv.second.de);
    }
    dense_map().clear();
}
#endif

void grouped_tc_route(GroupWork& w, const int* idx, int P, cudaStream_t s) {
    if (!idx || !w.perm || !w.tile_e || !w.tile_j || !w.exp_start || !w.exp_cnt || !w.ntiles || P <= 0 || w.n_exp <= 0) return;
    const size_t smem = sizeof(int) * 2 * static_cast<size_t>(w.n_exp);
    if (smem > 65536u) return;
    const int force = moe_env_tc_tn();
    const int avg = P / std::max(1, w.n_exp);
    w.tn = (force == 16 || force == 32 || force == 64) ? force : avg >= 40 ? 64 : avg >= 12 ? 32 : 16;
    k_route<<<1, 1024, smem, s>>>(idx, P, w.n_exp, w.perm, w.tile_e, w.tile_j, w.exp_start, w.exp_cnt, w.ntiles, w.tn);
}

bool grouped_tc_gu(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* x, float* gu, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(false, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, x, gu, mode, code_mask, s);
}

bool grouped_tc_dn(GroupWork& w, const uint8_t* sec4, const ExpertDesc* desc, int layer_base, const uint8_t* const* slab_ptrs, int P, int top_k, int D, int I, const float* act, float* ye, int mode,
                   unsigned code_mask, cudaStream_t s) {
    return tc_go(true, w, sec4, desc, layer_base, slab_ptrs, P, top_k, D, I, act, ye, mode, code_mask, s);
}

namespace debug {
void div255_all(float* out256, cudaStream_t s) {
    if (!out256) return;
    k_div255<<<1, 256, 0, s>>>(out256);
}
void decode_sb(int code, const uint8_t* blocks, int n_sb, float* out, cudaStream_t s) {
    if (!blocks || !out || n_sb <= 0) return;
    k_debug_decode<<<n_sb, 32, 0, s>>>(code, blocks, out, e8p_dev());
}
void dot_rows(int code, const uint8_t* W, int rows, int K, const float* x, const Q8Blk* q8, float* out, cudaStream_t s) {
    if (!W || !out || (!q8 && !x) || rows <= 0 || K <= 0) return;
    const int grid = (rows + 3) / 4;
    if (q8) k_debug_dot<true><<<grid, 128, 0, s>>>(code, W, rows, K, q8, out, e8p_dev());
    else k_debug_dot<false><<<grid, 128, 0, s>>>(code, W, rows, K, x, out, e8p_dev());
}
}  // namespace debug

}  // namespace strata::q4lite::gpu
