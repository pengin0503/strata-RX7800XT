// src/kernels/cuda/rope.cu - P2.S2 + PR #19 W2-04: NEOX partial RoPE.
//
// Semantics from `ref/qsa.py` (`rope_freqs` + `rope_neox`), validated by `bench/micro/rope_xcheck`:
//     inv[i] = theta ** (-2i / n_rot)          i in [0, n_rot/2)
//     ang    = pos * inv
//     out[:half]      = a*cos - b*sin          a = x[:half], b = x[half:n_rot]
//     out[half:n_rot] = a*sin + b*cos
//
// Host builds the float64 cos/sin table once (with linear/YaRN scaling folded in), precomputing
// inv[i] (and YaRN ramp[i]) once per pair instead of per (pos, pair). Device kernel uses Wave32
// gfx1101 launch bounds, skips redundant tail copies when in-place (x == out), and vectorizes
// aligned float4 loads/stores while preserving bit-exact `rope_neox_pair` arithmetic (dKLD=0).
#include "strata/kernels/rope.hpp"
#include "strata/kernels/mrope.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace strata::kernels {

namespace {

#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && defined(__AMDGCN_WAVEFRONT_SIZE)
static_assert(__AMDGCN_WAVEFRONT_SIZE == 32, "rope.cu requires gfx1101 Wave32");
#endif

#if defined(__gfx1101__)
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T), (MIN_B))
#else
#define STRATA_ROPE_LAUNCH_BOUNDS(MAX_T, MIN_B) __launch_bounds__((MAX_T))
#endif

constexpr int kRopeWarpSize = 32;
constexpr int kRopeWarpsPerBlock = 4;
constexpr int kRopeThreads = kRopeWarpsPerBlock * kRopeWarpSize;

// The process's rope config (rope_scaling.hpp): one writer at startup, readers after.
RopeScaling g_rope_scaling;

__device__ __forceinline__ bool dev_aligned_f4(const void* p) { return ((uintptr_t) p & 15u) == 0u; }

__device__ __forceinline__ void copy_tail_f32(const float* xr, float* orow,
                                              int n_rot, int head_dim, int lane) {
    if (xr == orow || n_rot >= head_dim) return;
    const int tail = head_dim - n_rot;
    if (dev_aligned_f4(xr + n_rot) && dev_aligned_f4(orow + n_rot)) {
        const float4* xr4 = reinterpret_cast<const float4*>(xr + n_rot);
        float4* orow4 = reinterpret_cast<float4*>(orow + n_rot);
        const int tail4 = tail >> 2;
        for (int d4 = lane; d4 < tail4; d4 += kRopeWarpSize) orow4[d4] = xr4[d4];
        const int rem_start = n_rot + (tail4 << 2);
        if (rem_start + lane < head_dim) orow[rem_start + lane] = xr[rem_start + lane];
    } else {
        for (int d = n_rot + lane; d < head_dim; d += kRopeWarpSize) orow[d] = xr[d];
    }
}

// One Wave32 warp (32 lanes) per row: coalesced 128-byte loads/stores across pairs and tail.
// Rotation writes strictly inside [0, n_rot) and tail copy writes strictly inside [n_rot, head_dim),
// so the two ranges are disjoint and race-free even in-place (x == out).
__global__ void STRATA_ROPE_LAUNCH_BOUNDS(kRopeThreads, 4)
rope_neox_kernel(const float* x, float* out, long long rows,
                 int head_dim, int n_rot, const float* __restrict__ cos_tab,
                 const float* __restrict__ sin_tab, const int* __restrict__ pos,
                 const int32_t* __restrict__ mtab) {
    const int lane = (int) (threadIdx.x & (kRopeWarpSize - 1));
    const long long r = ((long long) blockIdx.x * kRopeWarpsPerBlock) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const int half = n_rot >> 1;
    const float* xr = x + r * head_dim;
    float* orow = out + r * head_dim;

    copy_tail_f32(xr, orow, n_rot, head_dim, lane);

    const int pr = pos[r] < 0 ? 0 : pos[r];
    if (mtab == nullptr) {
        const float* cr = cos_tab + (size_t) pr * half;
        const float* sr = sin_tab + (size_t) pr * half;
        for (int i = lane; i < half; i += kRopeWarpSize) {
            rope_neox_pair(xr[i], xr[half + i], __ldg(cr + i), __ldg(sr + i), orow[i], orow[half + i]);
        }
        return;
    }

    for (int i = lane; i < half; i += kRopeWarpSize) {
        const int mp = mrope_pos(mtab, pr, i);
        const size_t toff = (size_t) (mp < 0 ? 0 : mp) * half;
        rope_neox_pair(xr[i], xr[half + i], __ldg(cos_tab + toff + i), __ldg(sin_tab + toff + i),
                       orow[i], orow[half + i]);
    }
}

void write_cs_guarded(double ang, double ms, float& cos_out, float& sin_out) {
    const float c = (float) (std::cos(ang) * ms);
    const float s = (float) (std::sin(ang) * ms);
    if (std::isfinite(c) && std::isfinite(s)) {
        cos_out = c;
        sin_out = s;
    } else {
        cos_out = 1.0f;
        sin_out = 0.0f;
    }
}

}  // namespace

void rope_scaling_set(const RopeScaling& scaling) { g_rope_scaling = scaling; }
const RopeScaling& rope_scaling() { return g_rope_scaling; }

void build_rope_table(int n_rot, double theta, int max_pos, float* cos_tab, float* sin_tab) {
    if (n_rot <= 0 || (n_rot & 1) != 0 || max_pos <= 0 || cos_tab == nullptr || sin_tab == nullptr) return;
    const int half = n_rot >> 1;
    const double safe_theta = (theta > 0.0 && std::isfinite(theta)) ? theta : 1.0;
    std::vector<double> inv(half);
    for (int i = 0; i < half; ++i) {
        inv[i] = std::pow(safe_theta, -2.0 * (double) i / (double) n_rot);
    }
    for (int p = 0; p < max_pos; ++p) {
        const size_t row = (size_t) p * half;
        for (int i = 0; i < half; ++i) {
            const double ang = (double) p * inv[i];
            write_cs_guarded(ang, 1.0, cos_tab[row + i], sin_tab[row + i]);
        }
    }
}

void build_rope_table(int n_rot, const RopeScaling& sc, int max_pos, float* cos_tab, float* sin_tab) {
    if (sc.type == RopeScalingType::None) {
        build_rope_table(n_rot, sc.freq_base, max_pos, cos_tab, sin_tab);
        return;
    }
    if (n_rot <= 0 || (n_rot & 1) != 0 || max_pos <= 0 || cos_tab == nullptr || sin_tab == nullptr) return;
    const int half = n_rot >> 1;
    const double safe_base = (sc.freq_base > 0.0 && std::isfinite(sc.freq_base)) ? sc.freq_base : 1.0;
    const double fs = std::isfinite(sc.freq_scale()) ? sc.freq_scale() : 1.0;
    const double ms = std::isfinite(sc.mscale()) ? sc.mscale() : 1.0;
    double cd[2];
    sc.corr_dims(n_rot, cd);
    const bool correct = sc.ext_factor != 0;

    std::vector<double> inv(half);
    std::vector<double> ramp(half, 0.0);
    for (int i = 0; i < half; ++i) {
        inv[i] = std::pow(safe_base, -2.0 * (double) i / (double) n_rot);
        if (correct) {
            // Wave s11p33: keep YaRN ramp in FP64 throughout build_rope_table.
            const double span = (cd[1] - cd[0] > 0.001) ? (cd[1] - cd[0]) : 0.001;
            double y = ((double) i - cd[0]) / span;
            y = (y < 0.0) ? 0.0 : ((y > 1.0) ? 1.0 : y);
            ramp[i] = (1.0 - y) * sc.ext_factor;
        }
    }
    for (int p = 0; p < max_pos; ++p) {
        const size_t row = (size_t) p * half;
        for (int i = 0; i < half; ++i) {
            const double extrap = (double) p * inv[i];
            const double interp = fs * extrap;
            const double ang = correct ? (interp * (1.0 - ramp[i]) + extrap * ramp[i]) : interp;
            write_cs_guarded(ang, ms, cos_tab[row + i], sin_tab[row + i]);
        }
    }
}

void rope_neox_apply(const float* x, float* out, int64_t rows, int head_dim, int n_rot, const float* cos_tab,
                     const float* sin_tab, const int* pos, void* stream) {
    if (rows <= 0 || n_rot <= 0 || head_dim <= 0) return;
    if (x == nullptr || out == nullptr || cos_tab == nullptr || sin_tab == nullptr || pos == nullptr) return;
    if ((n_rot & 1) != 0 || n_rot > head_dim) {
        std::fprintf(stderr, "rope_neox_apply: n_rot %d must be even and <= head_dim %d\n", n_rot, head_dim);
        std::exit(1);
    }
    const int64_t grid_i64 = (rows + kRopeWarpsPerBlock - 1) / kRopeWarpsPerBlock;
    if (grid_i64 <= 0 || grid_i64 > 0x7fffffffLL) {
        std::fprintf(stderr, "rope_neox_apply: grid %lld out of range\n", (long long) grid_i64);
        std::exit(1);
    }
    const unsigned grid = (unsigned) grid_i64;
    rope_neox_kernel<<<grid, kRopeThreads, 0, (cudaStream_t) stream>>>(x, out, rows, head_dim, n_rot, cos_tab,
                                                                       sin_tab, pos, mrope_table());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "rope_neox_apply launch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
#if !defined(__HIP_PLATFORM_AMD__)
    if (stream == nullptr) {
        const cudaError_t se = cudaDeviceSynchronize();
        if (se != cudaSuccess) {
            std::fprintf(stderr, "rope_neox_apply sync: %s\n", cudaGetErrorString(se));
            std::exit(1);
        }
    }
#endif
}

}  // namespace strata::kernels
