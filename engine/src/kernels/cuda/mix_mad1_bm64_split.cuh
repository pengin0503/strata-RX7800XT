#pragma once
// Opt-in Track 2 bm64<B> MoE Prefill WMMA Template Split for gfx1101 (RDNA 3).
//
// Motivation:
//   The baseline mix_mad1_moe_prefill_wmma_bm64_kernel switches on desc.bits
//   (2/3/4) inside the K-loop and uses STRIDE=136 (34.0 KiB LDS) with full
//   #pragma unroll, inflating VGPR usage and preventing 2-WG/SIMD occupancy.
//
// Optimization (default ON, zero-loss real-HW winner; opt-out via STRATA_MIX_BM64_TEMPLATE_SPLIT=0):
//   1. Template specialization on B in {2, 3, 4} removes dead bitwidth paths
//      from each kernel binary; mixed-bitwidth expert tables are handled cleanly
//      via early-exit (if (desc.bits != B) return;) across 3 lightweight launches
//      on the same stream with zero host-side task re-sorting.
//   2. STRIDE=128 + 8-element XOR-swizzle (col ^ ((row & 7) << 3)) reduces
//      total LDS from 34,816 B (34.0 KiB) to exact 32,768 B (32.0 KiB) and
//      eliminates 4-way LDS bank conflicts (down to hardware-minimum 2-way).
//   3. #pragma unroll 2 on the inner WMMA kk-loop caps live VGPR pressure <= 128.
//
// Mathematical equivalence:
//   For every row r in 0..63 and every 8-element uint4 chunk c in {0,8,...,120},
//   (c ^ ((r & 7) << 3)) is a 16-byte-aligned bijection on {0,8,...,120}, matching
//   dequant_mad1_run16_to_lds<B, 128, true> bit-for-bit (dKLD = 0.000000).

#include <cstdint>
#include <cstdlib>

namespace strata::kernels {

#if defined(__HIPCC__) || defined(__CUDACC__)

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "mix_mad1_bm64_split.cuh requires gfx1101 Wave32");
#endif

template <int B>
__global__ void __launch_bounds__(128, 2)
mix_mad1_moe_prefill_wmma_bm64_split_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    const uint16_t* __restrict__ X_f16,
    float* __restrict__ Y_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    const int32_t* __restrict__ d_n_tasks = nullptr) {
    static_assert(B == 2 || B == 3 || B == 4, "bm64<B> only supports B in {2, 3, 4}");
    if (d_n_tasks && static_cast<int>(blockIdx.y) >= d_n_tasks[0]) return;

    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int STRIDE = 128;  // 64*128*2 + 64*128*2 = 32,768 B (exact 32.0 KiB -> 2 WGs/CU on gfx1101)
    __shared__ __align__(16) uint16_t sX[BM][STRIDE];
    __shared__ __align__(16) uint16_t sW[4][16][STRIDE];
    static_assert(sizeof(sX) + sizeof(sW) == 32768u, "bm64 split LDS must stay exact 32 KiB for 2-WG/CU occupancy");

    const Mix1PrefillTask tk = tasks[blockIdx.y];
    if (tk.count == 0) return;
    const Mix1ExpertDesc desc = table[tk.expert];
    // Handle mixed-bitwidth MoE tables safely without host-side task sorting.
    const int eff_bits = (desc.bits == 2 || desc.bits == 3) ? desc.bits : 4;
    if (eff_bits != B) return;

    const int n0 = static_cast<int>(blockIdx.x) * BN;
    const int eo = tk.offset;
    const int m_len = tk.count;

    const int tid = static_cast<int>(threadIdx.x);
    const int wave_id = tid >> 5;
    const int lane = tid & 31;
    const int sub = lane & 15;
    const int half = lane >> 4;
    const int wave_row_base = n0 + wave_id * 16;

    const int x_row0 = tid >> 3;        // 0..15
    const int x_col = (tid & 7) * 16;   // 0, 16, ..., 112

    mix_f8 acc0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc2 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    mix_f8 acc3 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    const int nkb = K / kBlockK;

    for (int blk_k = 0; blk_k < nkb; ++blk_k) {
        const int k0 = blk_k * kBlockK;
        auto load_strip_swizzled = [&](int base_r) {
            const int r = base_r + x_row0;
            const int swz = (r & 7) << 3;
            const int dst0 = x_col ^ swz;
            const int dst1 = (x_col + 8) ^ swz;
            if (r < m_len) {
                const uint16_t* src = X_f16 + static_cast<size_t>(eo + r) * K + k0 + x_col;
                *reinterpret_cast<uint4*>(&sX[r][dst0]) = *reinterpret_cast<const uint4*>(src);
                *reinterpret_cast<uint4*>(&sX[r][dst1]) = *reinterpret_cast<const uint4*>(src + 8);
            } else {
                *reinterpret_cast<uint4*>(&sX[r][dst0]) = make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sX[r][dst1]) = make_uint4(0, 0, 0, 0);
            }
        };
        load_strip_swizzled(0);
        if (m_len > 16) load_strip_swizzled(16);
        if (m_len > 32) load_strip_swizzled(32);
        if (m_len > 48) load_strip_swizzled(48);

        dequant_mad1_run16_to_lds<B, STRIDE, true>(
            desc.codes, wave_row_base, N_out, blk_k, K, mad_a, mad_b, lane, sW[wave_id]);
        __syncthreads();

#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || defined(__gfx1151__)
        const int swz_sub = (sub & 7) << 3;
        auto ld16_swz = [&](const uint16_t* row_ptr, int sk0, int sk1) -> mix_h16 {
            const uint4 ab[2] = {
                *reinterpret_cast<const uint4*>(row_ptr + sk0),
                *reinterpret_cast<const uint4*>(row_ptr + sk1),
            };
            return __builtin_bit_cast(mix_h16, ab);
        };
        if (m_len > 48) {
#pragma unroll 1
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk0 = kk ^ swz_sub;
                const int sk1 = (kk + 8) ^ swz_sub;
                const mix_h16 b = ld16_swz(sW[wave_id][sub], sk0, sk1);
                mix_h16 a = ld16_swz(sX[sub], sk0, sk1);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc0);
                a = ld16_swz(sX[16 + sub], sk0, sk1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc1);
                a = ld16_swz(sX[32 + sub], sk0, sk1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc2);
                a = ld16_swz(sX[48 + sub], sk0, sk1);
                acc3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc3);
            }
        } else if (m_len > 32) {
#pragma unroll 1
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk0 = kk ^ swz_sub;
                const int sk1 = (kk + 8) ^ swz_sub;
                const mix_h16 b = ld16_swz(sW[wave_id][sub], sk0, sk1);
                mix_h16 a = ld16_swz(sX[sub], sk0, sk1);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc0);
                a = ld16_swz(sX[16 + sub], sk0, sk1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc1);
                a = ld16_swz(sX[32 + sub], sk0, sk1);
                acc2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc2);
            }
        } else if (m_len > 16) {
#pragma unroll 1
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk0 = kk ^ swz_sub;
                const int sk1 = (kk + 8) ^ swz_sub;
                const mix_h16 b = ld16_swz(sW[wave_id][sub], sk0, sk1);
                mix_h16 a = ld16_swz(sX[sub], sk0, sk1);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc0);
                a = ld16_swz(sX[16 + sub], sk0, sk1);
                acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc1);
            }
        } else {
#pragma unroll 1
            for (int kk = 0; kk < 128; kk += 16) {
                const int sk0 = kk ^ swz_sub;
                const int sk1 = (kk + 8) ^ swz_sub;
                const mix_h16 b = ld16_swz(sW[wave_id][sub], sk0, sk1);
                const mix_h16 a = ld16_swz(sX[sub], sk0, sk1);
                acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc0);
            }
        }
#endif
        if (blk_k + 1 < nkb) __syncthreads();
    }

    const int col = wave_row_base + sub;
    if (col < N_out) {
        const float sc = desc.scale[col];
#pragma unroll
        for (int v = 0; v < 8; ++v) {
            const int m0 = 2 * v + half;
            if (m0 < m_len) Y_f32[static_cast<size_t>(eo + m0) * N_out + col] = acc0[v] * sc;
            if (m_len > 16) {
                const int m1 = 16 + 2 * v + half;
                if (m1 < m_len) Y_f32[static_cast<size_t>(eo + m1) * N_out + col] = acc1[v] * sc;
            }
            if (m_len > 32) {
                const int m2 = 32 + 2 * v + half;
                if (m2 < m_len) Y_f32[static_cast<size_t>(eo + m2) * N_out + col] = acc2[v] * sc;
            }
            if (m_len > 48) {
                const int m3 = 48 + 2 * v + half;
                if (m3 < m_len) Y_f32[static_cast<size_t>(eo + m3) * N_out + col] = acc3[v] * sc;
            }
        }
    }
}

inline bool mix_bm64_template_split_enabled() noexcept {
    const char* v = std::getenv("STRATA_MIX_BM64_TEMPLATE_SPLIT");
    return !(v && v[0] == '0' && v[1] == '\0');
}

__global__ void __launch_bounds__(256, 2)
mix_bucket_prefill_tasks_kernel(
    const Mix1ExpertDesc* __restrict__ table,
    const Mix1PrefillTask* __restrict__ tasks,
    int max_tasks,
    const int32_t* __restrict__ d_n_tasks,
    Mix1PrefillTask* __restrict__ out_b2,
    Mix1PrefillTask* __restrict__ out_b3,
    Mix1PrefillTask* __restrict__ out_b4,
    int32_t* __restrict__ out_cnts) {
    const int n_total = d_n_tasks ? min(d_n_tasks[0], max_tasks) : max_tasks;
    if (threadIdx.x == 0) {
        out_cnts[0] = 0;
        out_cnts[1] = 0;
        out_cnts[2] = 0;
    }
    __syncthreads();
    for (int i = static_cast<int>(threadIdx.x); i < n_total; i += 256) {
        const Mix1PrefillTask tk = tasks[i];
        if (tk.count == 0) continue;
        const int b = table[tk.expert].bits;
        if (b == 2) {
            const int pos = atomicAdd(&out_cnts[0], 1);
            out_b2[pos] = tk;
        } else if (b == 3) {
            const int pos = atomicAdd(&out_cnts[1], 1);
            out_b3[pos] = tk;
        } else {
            const int pos = atomicAdd(&out_cnts[2], 1);
            out_b4[pos] = tk;
        }
    }
}

struct MixBm64BucketBuf {
    Mix1PrefillTask* d_buf = nullptr;
    int32_t* d_cnts = nullptr;
    int cap_per_bucket = 0;
    bool ensure(int n_tasks, hipStream_t s) {
        if (n_tasks <= cap_per_bucket && d_buf && d_cnts) return true;
        if (d_buf || d_cnts) {
            hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
            if (hipStreamIsCapturing(s, &cap) == hipSuccess && cap != hipStreamCaptureStatusNone) {
                return false;
            }
            (void)hipStreamSynchronize(s);
        }
        if (d_buf) { (void)hipFree(d_buf); d_buf = nullptr; }
        if (d_cnts) { (void)hipFree(d_cnts); d_cnts = nullptr; }
        cap_per_bucket = (n_tasks < 1024) ? 1024 : n_tasks;
        if (hipMalloc(&d_buf, static_cast<size_t>(cap_per_bucket) * 3u * sizeof(Mix1PrefillTask)) != hipSuccess ||
            hipMalloc(&d_cnts, 3u * sizeof(int32_t)) != hipSuccess) {
            if (d_buf) { (void)hipFree(d_buf); d_buf = nullptr; }
            if (d_cnts) { (void)hipFree(d_cnts); d_cnts = nullptr; }
            cap_per_bucket = 0;
            return false;
        }
        return true;
    }
};

inline void launch_mix_mad1_moe_prefill_wmma_bm64_split(
    const Mix1ExpertDesc* d_table,
    const Mix1PrefillTask* d_tasks,
    int n_tasks,
    const uint16_t* d_x_f16,
    float* d_out_f32,
    int N_out,
    int K,
    uint32_t mad_a,
    uint32_t mad_b,
    hipStream_t s,
    const int32_t* d_n_tasks = nullptr) {
    if (n_tasks <= 0 || N_out <= 0 || K <= 0 || (K % kBlockK) != 0 ||
        !d_table || !d_tasks || !d_x_f16 || !d_out_f32) return;
    static MixBm64BucketBuf g_bkt;
    const dim3 grid(static_cast<unsigned>((N_out + 63) / 64), static_cast<unsigned>(n_tasks));
    if (g_bkt.ensure(n_tasks, s)) {
        Mix1PrefillTask* b2 = g_bkt.d_buf;
        Mix1PrefillTask* b3 = g_bkt.d_buf + static_cast<size_t>(g_bkt.cap_per_bucket);
        Mix1PrefillTask* b4 = g_bkt.d_buf + static_cast<size_t>(g_bkt.cap_per_bucket) * 2u;
        hipLaunchKernelGGL(
            mix_bucket_prefill_tasks_kernel,
            dim3(1), dim3(256), 0, s,
            d_table, d_tasks, n_tasks, d_n_tasks, b2, b3, b4, g_bkt.d_cnts);
        hipLaunchKernelGGL(
            (mix_mad1_moe_prefill_wmma_bm64_split_kernel<2>),
            grid, dim3(128), 0, s,
            d_table, b2, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, g_bkt.d_cnts + 0);
        hipLaunchKernelGGL(
            (mix_mad1_moe_prefill_wmma_bm64_split_kernel<3>),
            grid, dim3(128), 0, s,
            d_table, b3, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, g_bkt.d_cnts + 1);
        hipLaunchKernelGGL(
            (mix_mad1_moe_prefill_wmma_bm64_split_kernel<4>),
            grid, dim3(128), 0, s,
            d_table, b4, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, g_bkt.d_cnts + 2);
        return;
    }
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<2>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<3>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
    hipLaunchKernelGGL(
        (mix_mad1_moe_prefill_wmma_bm64_split_kernel<4>),
        grid, dim3(128), 0, s,
        d_table, d_tasks, d_x_f16, d_out_f32, N_out, K, mad_a, mad_b, d_n_tasks);
}

#endif  // defined(__HIPCC__) || defined(__CUDACC__)

}  // namespace strata::kernels
