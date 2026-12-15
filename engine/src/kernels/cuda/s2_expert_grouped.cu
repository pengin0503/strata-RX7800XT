// src/kernels/cuda/s2_expert_grouped.cu - R4's grouped GPU expert.  Read the header first.
//
// THE ARITHMETIC IS `src/kernels/cpu/expert.cpp`'s, over the same bytes, one warp per output row.
//
//     sum_j (c_j - 1) * d_w * xhat_j * d_x   ==   d_w * d_x * ( sum_j c_j*xhat_j  -  sum_j xhat_j )
//
// Both sums are INT8 x INT8, so both are `__dp4a` - four multiply-accumulates per instruction, exact in
// integer and with no dequantization inside the loop.  The weight scale `d_w` is fp16 (one per 64 elements)
// and the activation scale `d_x` is fp16 (one per 32 elements), so the float work is one multiply-add per
// 32-element chunk rather than one per element.
//
// PR #19 Wave 2 (W2-05): ROCm 10.2 64-bit kWarpFullMask, Wave32 __launch_bounds__, <= 65536 B/CU LDS static checks,
// 128-bit uint4/float4 coalesced access hints, and deduplicated quantized-row load & scratch dispatch (Delta-KLD = 0).
// Wave 24: Modular split into s2_expert_grouped_kernels.cuh + RDNA3/RDNA4 Wave32 DPP reductions + SoA LDS staging.
#include "strata/kernels/s2_expert_grouped.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/hip_wave32_primitives.cuh"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/f16_bits.hpp"

#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/verify_kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {

// ROCm 6.3+ / 10.2 HIP warp-sync builtins require 64-bit lane masks even on Wave32 (gfx1101).
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIP_DEVICE_COMPILE__)
constexpr unsigned long long kWarpFullMask = 0xffffffffull;
#if defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "s2_expert_grouped requires gfx1101 Wave32");
#endif
#else
constexpr unsigned int kWarpFullMask = 0xffffffffu;
#endif

constexpr int THREADS = 256;
constexpr std::size_t kGfx1101MaxLdsBytes = 65536u;

// THE BLOB'S OWN GEOMETRY, from `include/strata/kernels/cpu/expert.hpp`.
constexpr int H = strata::core::kCompiledGeometry.n_embd;
constexpr int FF = strata::core::kCompiledGeometry.n_ff;
static_assert(H == strata::core::kCompiledGeometry.n_embd && FF == strata::core::kCompiledGeometry.n_ff,
              "s2_expert_grouped is compiled for core/geometry.hpp");
constexpr int QK = 64;                       // Q2_0's group: one fp16 scale per 64 weights
constexpr int ROW_GU = H / 4;                // 640 B of codes per gate/up row (2 bits per element)
constexpr int ROW_D = FF / 4;                // 160 B per down row
constexpr int SC_GU = H / QK;                // 40 fp16 scales per gate/up row
constexpr int SC_D = FF / QK;                // 10 per down row
constexpr size_t O_D_CODES = (size_t) 2 * FF * ROW_GU;
constexpr size_t O_GU_SCALES = O_D_CODES + (size_t) H * ROW_D;
constexpr size_t O_D_SCALES = O_GU_SCALES + (size_t) 2 * FF * SC_GU * 2;

// Plan v0.3 P6: experts GROUPED geometry constants.
constexpr int GU_CHUNKS = (H / 32 + 31) / 32;
constexpr int GMAX = 8;
constexpr int kGroupPasses = (kVerifyMaxT + GMAX - 1) / GMAX;
static_assert(kGroupPasses * GMAX >= kVerifyMaxT, "a verify window's group can exceed the passes' entries");
constexpr int GU_ROWS = 32;                      // gate/up rows per block: 4 per warp
constexpr int D_ROWS = 64;                       // down rows per block: 8 per warp
static_assert((2 * FF) % GU_ROWS == 0 && H % D_ROWS == 0 && H % 32 == 0 && FF % 32 == 0,
              "s2_expert_grouped requires geometry divisible by tile/block sizes");

inline bool is_aligned16(const void* p) {
    return ((uintptr_t) p & 15u) == 0;
}

#include "s2_expert_grouped_kernels.cuh"

void check(const char* who, void* stream) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "%s launch: %s\n", who, cudaGetErrorString(e));
        std::exit(1);
    }
    (void) stream;
}

std::atomic<int> g_select_old{-1};
std::atomic<int> g_last_path{-1};

bool old_kernels() {
    const int s = g_select_old.load(std::memory_order_relaxed);
    if (s >= 0) return s != 0;
    const char* e = std::getenv("STRATA_OLD_GROUPED");
    return e != nullptr && e[0] == '1';
}

bool s2_shelf_opt_on() {
#if defined(__HIP_PLATFORM_AMD__)
    static std::atomic<int> cached{-1};  // -1 unknown, 0 off, 1 on
    int v = cached.load(std::memory_order_acquire);
    if (v >= 0) return v != 0;
    const char* e = std::getenv("STRATA_SHELF_MMVQ_OPT");
    if (e != nullptr && e[0] != '\0') {
        v = (e[0] == '0' || e[0] == 'f' || e[0] == 'F') ? 0 : 1;
    } else {
        int dev = 0;
        cudaDeviceProp p{};
        v = (cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&p, dev) == cudaSuccess &&
             strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1101") && p.warpSize == 32) ? 1 : 0;
    }
    cached.store(v, std::memory_order_release);
    return v != 0;
#else
    return false;
#endif
}

long long pair_min_hits() {
    if (g_select_old.load(std::memory_order_relaxed) >= 0) return 0;
    const char* e = std::getenv("STRATA_GROUPED_PAIR_MIN_HITS");
    return e != nullptr ? std::atoll(e) : 0LL;
}

bool new_grouped(const void* x_q8_0, const void* scratch) {
    const bool fast = !old_kernels() && ((uintptr_t) x_q8_0 & 3) == 0 && ((uintptr_t) scratch & 3) == 0;
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

bool new_hit(const void* blob_base, long long blob_bytes, const void* x_q8_0, const void* scratch, long long cap) {
    const bool fast = new_grouped(x_q8_0, scratch) && ((uintptr_t) blob_base & 7) == 0 && (blob_bytes & 7) == 0 &&
                      cap >= pair_min_hits();
    g_last_path.store(fast ? 1 : 0, std::memory_order_relaxed);
    return fast;
}

struct GroupedScratchView {
    float* gate_up;
    uint8_t* h_q8_0;
    float* h_scales;
};

GroupedScratchView carve_grouped_scratch(void* scratch, int64_t n_entries) {
    const uint64_t gu_bytes = ((uint64_t) n_entries * (uint64_t) (2 * FF) * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) n_entries * (uint64_t) (FF / 32) * 34 + 15) & ~15ull;
    uint8_t* base = (uint8_t*) scratch;
    return {(float*) base, base + gu_bytes, (float*) (base + gu_bytes + q8_bytes)};
}

void launch_hit_gu(bool fast, const uint8_t* blob_base, const int32_t* slot_index, long long blob_bytes,
                   const uint8_t* x_q8_0, const float* x_scales, float* gate_up, long long cap,
                   const int32_t* d_count, const int32_t* dst_index, int tok_div, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) FF;
        gu_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    } else {
        const long long rows = cap * 2LL * FF;
        gu_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, blob_bytes, x_q8_0, x_scales, gate_up, (int) cap, d_count, dst_index, tok_div);
    }
}

bool swiglu_q8_on() {
    const char* e = std::getenv("STRATA_S2_SWIGLU_Q8");
    return e == nullptr || e[0] != '0';
}

void launch_hit_swiglu_q8(bool fast, float* gate_up, uint8_t* h_q8_0, float* h_scales, long long cap,
                          const float* x_scales, void* stream, const char* tag) {
    static_assert(FF % 32 == 0, "the fused SwiGLU + Q8_0 kernel works in whole 32-value blocks");
    cudaStream_t cs = (cudaStream_t) stream;
    const long long pairs = cap * (long long) FF;
    if (fast && x_scales != nullptr && swiglu_q8_on()) {
        const long long n_blocks = pairs >> 5;
        const int warps = THREADS / 32;
        swiglu_quantize_q8_0_scaled_kernel<<<(unsigned) ((n_blocks + warps - 1) / warps), THREADS, 0, cs>>>(
            gate_up, pairs, h_q8_0, h_scales);
        check(tag, stream);
    } else {
#if defined(STRATA_EXPERIMENTAL_SM60)
        if (strata::kernels::fuse_decode()) {
            if (x_scales != nullptr)
                swilu_quantize_q8_0_scaled(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, h_scales, stream);
            else
                swilu_quantize_q8_0(gate_up, gate_up + pairs, gate_up, pairs, 1, h_q8_0, stream);
        } else
#endif
        {
            if ((pairs & 3) == 0 && is_aligned16(gate_up)) {
                const long long n4 = pairs >> 2;
                swiglu_vec4_kernel<<<(unsigned) ((n4 + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
                    reinterpret_cast<float4*>(gate_up), n4);
            } else {
                swiglu_kernel<<<(unsigned) ((pairs + THREADS - 1) / THREADS), THREADS, 0, cs>>>(gate_up, pairs);
            }
            check(tag, stream);
            if (x_scales != nullptr) quantize_q8_0_scaled(gate_up, h_q8_0, h_scales, pairs, stream);
            else quantize_q8_0(gate_up, h_q8_0, pairs, stream);
        }
    }
}

void launch_hit_down(bool fast, const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                     long long blob_bytes, const uint8_t* h_q8_0, const float* h_scales, float* out, long long cap,
                     const int32_t* d_count, cudaStream_t cs) {
    const int warps = THREADS / 32;
    if (fast) {
        const long long pairs = cap * (long long) (H / 2);
        if constexpr (FF / 32 <= 16) {
            if (s2_shelf_opt_on()) {
                const int half_warps = THREADS / 16;
                down_pair_w32_half_kernel<<<(unsigned) ((pairs + half_warps - 1) / half_warps), THREADS, 0, cs>>>(
                    blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
                return;
            }
        }
        down_pair_kernel<<<(unsigned) ((pairs + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    } else {
        const long long rows = cap * (long long) H;
        down_kernel<<<(unsigned) ((rows + warps - 1) / warps), THREADS, 0, cs>>>(
            blob_base, slot_index, dst_index, blob_bytes, h_q8_0, h_scales, out, (int) cap, d_count);
    }
}

void hit_grouped_s2_impl(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                         const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                         const float* x_scales, int tok_div, void* scratch, float* out, void* stream,
                         const char* gu_tag, const char* swiglu_tag, const char* down_tag) {
    if (cap <= 0) return;
    if (!blob_base || !slot_index || !dst_index || !x_q8_0 || !scratch || !out || cap > INT32_MAX) {
        std::fprintf(stderr, "%s: invalid null buffer or cap=%lld\n", gu_tag, (long long) cap);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const bool fast = new_hit(blob_base, blob_bytes, x_q8_0, scratch, cap);
    const GroupedScratchView sv = carve_grouped_scratch(scratch, cap);
    launch_hit_gu(fast, blob_base, slot_index, blob_bytes, x_q8_0, x_scales, sv.gate_up, cap, d_count,
                  tok_div > 0 ? dst_index : nullptr, tok_div, cs);
    check(gu_tag, stream);
    launch_hit_swiglu_q8(fast, sv.gate_up, sv.h_q8_0, sv.h_scales, cap, x_scales, stream, swiglu_tag);
    launch_hit_down(fast, blob_base, slot_index, dst_index, blob_bytes, sv.h_q8_0,
                    x_scales != nullptr ? sv.h_scales : nullptr, out, cap, d_count, cs);
    check(down_tag, stream);
}

void grouped_s2_impl(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                     const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                     const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream,
                     int max_group) {
    if (cap_groups <= 0 || cap_entries <= 0) return;
    if (!grp_ptr || !grp_start || !n_groups || !ent_dst || !ent_tok || !x_q8_0 || !scratch || !out ||
        cap_groups > 65535 || cap_entries > INT32_MAX) {
        std::fprintf(stderr, "moe_grouped_s2: invalid null buffer or dims (groups=%lld entries=%lld)\n",
                     (long long) cap_groups, (long long) cap_entries);
        std::exit(1);
    }
    if (max_group < 1 || max_group > kGroupPasses * GMAX) {
        std::fprintf(stderr, "moe_grouped_s2: a group of %d entries, at most %d\n", max_group, kGroupPasses * GMAX);
        std::exit(1);
    }
    constexpr bool kWide = kGroupPasses > 1;
    const bool second = kWide && max_group > GMAX;
    cudaStream_t cs = (cudaStream_t) stream;
    const GroupedScratchView sv = carve_grouped_scratch(scratch, cap_entries);
    const bool fast = new_grouped(x_q8_0, scratch);
    const bool single_entry = cap_entries <= 16 && !second;
    const bool shelf_opt = fast && s2_shelf_opt_on();
    const bool quad_entry = !single_entry && max_group <= 4;
    {
        const dim3 grid((unsigned) (2 * FF / GU_ROWS), (unsigned) cap_groups);
        if (shelf_opt) {
            if (single_entry)
                gu_grouped_t_packed_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                           x_scales, sv.gate_up, (int) cap_entries);
            else if (quad_entry)
                gu_grouped_t_packed_kernel<0, 4><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                           x_scales, sv.gate_up, (int) cap_entries);
            else
                gu_grouped_t_packed_kernel<0, GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                              x_scales, sv.gate_up, (int) cap_entries);
            if constexpr (kWide)
                if (second)
                    gu_grouped_t_packed_kernel<GMAX, GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                                     x_scales, sv.gate_up, (int) cap_entries);
        } else if (fast) {
            if (single_entry)
                gu_grouped_t_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                    x_scales, sv.gate_up, (int) cap_entries);
            else
                gu_grouped_t_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                 x_scales, sv.gate_up, (int) cap_entries);
            if constexpr (kWide)
                if (second)
                    gu_grouped_t_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                        x_scales, sv.gate_up, (int) cap_entries);
        } else {
            gu_grouped_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0, x_scales,
                                                           sv.gate_up, (int) cap_entries);
            if constexpr (kWide)
                if (second)
                    gu_grouped_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_tok, x_q8_0,
                                                                      x_scales, sv.gate_up, (int) cap_entries);
        }
        check("moe_grouped_s2/gu", stream);
    }
    launch_hit_swiglu_q8(fast, sv.gate_up, sv.h_q8_0, sv.h_scales, cap_entries, x_scales, stream,
                         "moe_grouped_s2/swiglu_q8");
    {
        const dim3 grid((unsigned) (H / D_ROWS), (unsigned) cap_groups);
        const float* hs = x_scales != nullptr ? sv.h_scales : nullptr;
        if constexpr (FF / 32 <= 16) {
            if (shelf_opt) {
                if (single_entry)
                    down_grouped_t_half_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                               sv.h_q8_0, hs, out);
                else if (quad_entry)
                    down_grouped_t_half_kernel<0, 4><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                               sv.h_q8_0, hs, out);
                else
                    down_grouped_t_half_kernel<0, GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                                  sv.h_q8_0, hs, out);
                if constexpr (kWide)
                    if (second)
                        down_grouped_t_half_kernel<GMAX, GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                                         sv.h_q8_0, hs, out);
                check("moe_grouped_s2/down", stream);
                return;
            }
        }
        if (fast) {
            if (single_entry)
                down_grouped_t_kernel<0, 1><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                      sv.h_q8_0, hs, out);
            else
                down_grouped_t_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                   sv.h_q8_0, hs, out);
            if constexpr (kWide)
                if (second)
                    down_grouped_t_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                          sv.h_q8_0, hs, out);
        } else {
            down_grouped_kernel<0><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                             sv.h_q8_0, hs, out);
            if constexpr (kWide)
                if (second)
                    down_grouped_kernel<GMAX><<<grid, THREADS, 0, cs>>>(grp_ptr, grp_start, n_groups, ent_dst,
                                                                        sv.h_q8_0, hs, out);
        }
        check("moe_grouped_s2/down", stream);
    }
}

}  // namespace

void moe_grouped_select_old(int old) { g_select_old.store(old < 0 ? -1 : (old != 0 ? 1 : 0)); }

int moe_grouped_last_path() { return g_last_path.exchange(-1, std::memory_order_relaxed); }

uint64_t moe_hit_grouped_scratch_bytes(int64_t n_hits, int64_t n_embd, int64_t n_ff) {
    if (n_hits <= 0 || n_embd <= 0 || n_ff <= 0) return 0;
    const uint64_t gu = (uint64_t) n_hits * (uint64_t) (2 * n_ff) * 4;
    const uint64_t q8 = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 34;
    const uint64_t hs = (uint64_t) n_hits * (uint64_t) (n_ff / 32) * 4;
    const uint64_t xh = (uint64_t) (n_embd / 32) * 4;
    return ((gu + 15) & ~15ull) + ((q8 + 15) & ~15ull) + 2 * ((hs + 15) & ~15ull) +
           ((xh + 15) & ~15ull);
}

void moe_hit_grouped_s2(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                        int64_t n_hits, int64_t blob_bytes, const uint8_t* x_q8_0, void* scratch, float* out,
                        void* stream, const float* x_scales) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, nullptr, n_hits, blob_bytes, x_q8_0, x_scales, 0,
                        scratch, out, stream, "moe_hit_grouped_s2/gu", "moe_hit_grouped_s2/swiglu_q8",
                        "moe_hit_grouped_s2/down");
}

void moe_hit_select(const int32_t* ids, const int32_t* res_row, int k, int n_expert, int32_t* slot, int32_t* dst,
                    int32_t* count, void* stream) {
    if (k < 1 || k > 32) { std::fprintf(stderr, "moe_hit_select: k must be 1..32\n"); std::exit(1); }
    hit_select_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(ids, res_row, k, n_expert, slot, dst, count);
    check("moe_hit_select", stream);
}

void moe_hit_grouped_s2_dev(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                            const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                            void* scratch, float* out, void* stream, const float* x_scales) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, x_scales, 0,
                        scratch, out, stream, "moe_hit_grouped_s2_dev/gu", "moe_hit_grouped_s2_dev/swiglu_q8",
                        "moe_hit_grouped_s2_dev/down");
}

void moe_hit_select_multi(const int32_t* ids, const int32_t* res_row, int n, int n_expert, int32_t* slot, int32_t* dst,
                          int32_t* count, void* stream) {
    if (n < 1 || n > 128) { std::fprintf(stderr, "moe_hit_select_multi: n must be 1..128\n"); std::exit(1); }
    hit_select_multi_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, res_row, n, n_expert, slot, dst, count);
    check("moe_hit_select_multi", stream);
}

void moe_hit_grouped_s2_multi(const uint8_t* blob_base, const int32_t* slot_index, const int32_t* dst_index,
                              const int32_t* d_count, int64_t cap, int64_t blob_bytes, const uint8_t* x_q8_0,
                              const float* x_scales, int k_per_token, void* scratch, float* out, void* stream) {
    hit_grouped_s2_impl(blob_base, slot_index, dst_index, d_count, cap, blob_bytes, x_q8_0, x_scales, k_per_token,
                        scratch, out, stream, "moe_hit_grouped_s2_multi/gu", "moe_hit_grouped_s2_multi/swiglu_q8",
                        "moe_hit_grouped_s2_multi/down");
}

void moe_group_resident(const int32_t* ids, int n, int k_per_tok, const uint8_t* base, int64_t blob,
                        unsigned long long* grp_ptr, int32_t* grp_start, int32_t* counts, int32_t* ent_dst,
                        int32_t* ent_tok, void* stream) {
    if (n < 1 || n > 128) { std::fprintf(stderr, "moe_group_resident: n must be 1..128\n"); std::exit(1); }
    group_resident_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(ids, n, k_per_tok, base, (long long) blob, grp_ptr,
                                                               grp_start, counts, ent_dst, ent_tok);
    check("moe_group_resident", stream);
}

void moe_grouped_s2(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                    const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                    const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream) {
    grouped_s2_impl(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales,
                    scratch, out, stream, GMAX);
}

#if STRATA_VERIFY_MAX_T > 8
void moe_grouped_s2_wide(const unsigned long long* grp_ptr, const int32_t* grp_start, const int32_t* n_groups,
                         const int32_t* ent_dst, const int32_t* ent_tok, int64_t cap_groups, int64_t cap_entries,
                         const uint8_t* x_q8_0, const float* x_scales, void* scratch, float* out, void* stream,
                         int max_group) {
    grouped_s2_impl(grp_ptr, grp_start, n_groups, ent_dst, ent_tok, cap_groups, cap_entries, x_q8_0, x_scales,
                    scratch, out, stream, max_group);
}
#endif

void moe_hit_add(float* parts, const float* hit_out, const int32_t* dst, const int32_t* count, int64_t cap,
                 int64_t n_embd, void* stream) {
    if (cap <= 0 || n_embd <= 0) return;
    cudaStream_t cs = (cudaStream_t) stream;
    if ((n_embd & 3) == 0 && is_aligned16(parts) && is_aligned16(hit_out)) {
        const int n4 = (int) (n_embd >> 2);
        const unsigned bx = (unsigned) ((n4 + THREADS - 1) / THREADS < 8 ? (n4 + THREADS - 1) / THREADS : 8);
        add_hits_vec4_kernel<<<dim3(bx, (unsigned) cap), THREADS, 0, cs>>>(
            reinterpret_cast<float4*>(parts), reinterpret_cast<const float4*>(hit_out), dst, count, n4);
    } else {
        const unsigned bx = (unsigned) ((n_embd + THREADS - 1) / THREADS < 8 ? (n_embd + THREADS - 1) / THREADS : 8);
        add_hits_kernel<<<dim3(bx, (unsigned) cap), THREADS, 0, cs>>>(parts, hit_out, dst, count, (int) n_embd);
    }
    check("moe_hit_add", stream);
}

void moe_hit_grouped_s2_cpu_order(const uint8_t* blob_base, const int32_t* slot_index,
                                  const int32_t* dst_index, int64_t n_hits, int64_t blob_bytes,
                                  const uint8_t* x_q8_0, void* scratch, float* out, void* stream,
                                  const float* x_scales, float* gate_up_trace) {
    if (n_hits <= 0) return;
    if (x_scales == nullptr || !blob_base || !slot_index || !dst_index || !x_q8_0 || !scratch || !out ||
        n_hits > INT32_MAX / (2 * FF) || n_hits > INT32_MAX / H) {
        std::fprintf(stderr, "moe_hit_grouped_s2_cpu_order: invalid arguments (n_hits=%lld)\n", (long long) n_hits);
        std::exit(1);
    }
    cudaStream_t cs = (cudaStream_t) stream;
    const uint64_t gu_bytes = ((uint64_t) n_hits * 2 * FF * 4 + 15) & ~15ull;
    const uint64_t q8_bytes = ((uint64_t) n_hits * (FF / 32) * 34 + 15) & ~15ull;
    const uint64_t scale_bytes = ((uint64_t) n_hits * (FF / 32) * 4 + 15) & ~15ull;
    float* gu = (float*) scratch;
    uint8_t* hq = (uint8_t*) scratch + gu_bytes;
    float* hs = (float*) (hq + q8_bytes);
    float* hh = (float*) ((uint8_t*) hs + scale_bytes);
    float* xh = (float*) ((uint8_t*) hh + scale_bytes);
    activation_correction_kernel<<<(unsigned) ((H / 32 + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        x_q8_0, x_scales, xh, H / 32);
    check("cpu_order/input_correction", stream);
    const int rows_per_block = THREADS / 8;
    cpu_order_projection_kernel<false><<<(unsigned) ((n_hits * 2 * FF + rows_per_block - 1) / rows_per_block),
                                         THREADS, 0, cs>>>(
        blob_base, slot_index, dst_index, blob_bytes, x_q8_0, x_scales, xh, gu, (int) n_hits);
    check("cpu_order/gate_up", stream);
    if (gate_up_trace != nullptr &&
        cudaMemcpyAsync(gate_up_trace, gu, (size_t) n_hits * 2 * FF * sizeof(float),
                        cudaMemcpyDeviceToDevice, cs) != cudaSuccess) {
        std::fprintf(stderr, "cpu_order/gate_up_trace copy failed\n");
        std::exit(1);
    }
    cpu_order_swiglu_kernel<<<(unsigned) ((n_hits * FF + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        gu, (int) n_hits * FF);
    check("cpu_order/swiglu", stream);
    cpu_order_quantize_kernel<<<(unsigned) ((n_hits * (FF / 32) + THREADS - 1) / THREADS), THREADS, 0, cs>>>(
        gu, hq, hs, hh, (int) n_hits * (FF / 32));
    check("cpu_order/intermediate_quantize", stream);
    cpu_order_projection_kernel<true><<<(unsigned) ((n_hits * H + rows_per_block - 1) / rows_per_block),
                                        THREADS, 0, cs>>>(
        blob_base, slot_index, dst_index, blob_bytes, hq, hs, hh, out, (int) n_hits);
    check("cpu_order/down", stream);
}

}  // namespace strata::kernels
