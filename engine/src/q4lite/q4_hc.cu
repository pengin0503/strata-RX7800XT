// src/q4lite/q4_hc.cu - the fused hyper-connection read (Qwen4MoeTextGatedResidual) for 1..16 tokens: 2..3 launches instead of 9..10 per sub-layer.
//
//   hc_norm_rot      h -> hn (group RMS, 1 + w) and rot = FWHT-128(hn)                                   (was hc_norm + fwht128)
//   s8_split2        down(rot) and inject(rot): two packed S8_K matrices over the same input, one launch  (was 2 GEMVs)
//   hc_up_mix[_fwht] t -> silu(t / hc) -> FWHT-128 -> up GEMV -> sigmoid -> mean over branches -> x [and optional xr = FWHT-128(x)]
//                                                                                                        (was hc_down_act + fwht128 + GEMV + hc_mix [+ fwht128])
// All arithmetic is float32 with the same operations as the separate kernels; only the summation order of the GEMV differs from Ling's (as gemv_s8_split).
#include "q4_hc.hpp"
#include "strata/core/hip_wave32_primitives.cuh"

#include "ling32_dev.cuh"
#include "ling32_kernels.hpp"

#include <atomic>
#include <cstdint>
#include "../common/device_math.cuh"
#include <cstdlib>

#include "q4_env.hpp"

namespace strata::q4lite::gpu {
namespace dk = strata::ling32::gpu::dev;
}  // namespace strata::q4lite::gpu

#include "q4_hc_kernels.cuh"

#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
#include "../kernels/hip/swift_w7_kq_gr_callsite_bridge_gfx1101.hpp"
#include "../kernels/hip/swift_w8_to_w11_unified_bridge_gfx1101.hpp"
#endif

namespace strata::q4lite::gpu {

namespace {

constexpr uint32_t kHcEnvWave32    = 1u << 0;
constexpr uint32_t kHcEnvTwoLaunch = 1u << 1;
constexpr uint32_t kHcEnvValid     = 1u << 2;

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
inline bool hc_dev_is_warp32(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    cudaDeviceProp prop{};
    const bool ok = cudaGetDeviceProperties(&prop, d) == cudaSuccess && prop.warpSize == 32;
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}

inline bool is_aligned16(const void* p) { return ::strata::src_common::is_aligned16(p); }
#else
inline bool hc_dev_is_sm75_plus(int dev) {
    static std::atomic<int> cache[64];
    const int d = dev < 0 ? 0 : dev;
    if (d < 64) {
        const int c = cache[d].load(std::memory_order_relaxed);
        if (c != 0) return c == 2;
    }
    int major = 0, minor = 0;
    bool ok = true;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, d) == cudaSuccess) {
        ok = major * 10 + minor >= 75;
    } else {
        (void) cudaGetLastError();
    }
    if (d < 64) cache[d].store(ok ? 2 : 1, std::memory_order_relaxed);
    return ok;
}
#endif

template <int NT>
void run_split2(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if constexpr (NT > 4) {   // wide windows: RB rows per block share the activation loads
        constexpr int RB = NT >= 9 ? 4 : 2;
        k_s8_split2_nt<NT, RB><<<(rank + (q_inj ? hc : 0)) / RB, 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, hc, K, rot, t, raw);
        return;
    }
    if constexpr (NT <= 4) {
        if (q_inj) k_s8_split2<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
        else k_s8_split2<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
    }
}

#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
template <int NT>
void run_split2_w32(const int8_t* q_down, const float* e_down, int rank, const int8_t* q_inj, const float* e_inj, int hc, int K, const float* rot, float* t, float* raw, cudaStream_t s) {
    if constexpr (NT > 4) {
        run_split2<NT>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s);
        return;
    }
    if constexpr (NT <= 4) {
        if (q_inj) k_s8_split2_w32<NT><<<rank + hc, 128, 0, s>>>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw);
        else k_s8_split2_w32<NT><<<rank, 128, 0, s>>>(q_down, e_down, rank, q_down, e_down, hc, K, rot, t, raw);
    }
}
#endif

}  // namespace

uint32_t hc_resolve_env_flags() {
    uint32_t flags = kHcEnvValid;
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (env_is_one("STRATA_Q4_HC_WAVE32_FUSE")) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && hc_dev_is_warp32(dev)) flags |= kHcEnvWave32;
    }
    if (env_starts_one("STRATA_Q4_D_HC")) flags |= kHcEnvTwoLaunch;
#else
    const char* d_hc = std::getenv("STRATA_Q4_D_HC");
    if (d_hc && d_hc[0] == '0') {
        // explicitly disabled
    } else if (d_hc && d_hc[0] == '1') {
        flags |= kHcEnvTwoLaunch;
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || hc_dev_is_sm75_plus(dev)) flags |= kHcEnvTwoLaunch;
    }
#endif
    return flags;
}

bool hc_fused_ok(int hc, int D, int rank, int K, int N) { return hc == 4 && D == 2048 && rank == 256 && K == hc * D && N >= 1 && N <= 16; }   // 5..8 rows run as NT = 8, 9..16 as NT = 16 (rows beyond N are scratch: the buffers hold max_tokens >= 16 rows)

void hc_read_fused(const float* h, const float* norm_w, const int8_t* q_down, const float* e_down, const int8_t* q_up, const float* e_up, const int8_t* q_inj, const float* e_inj, int hc, int D, int rank,
                   float eps, int N, float* hn, float* rot, float* t, float* raw, float* x, cudaStream_t s, float* xr, uint32_t env_flags) {
    const uint32_t flags = (env_flags & kHcEnvValid) ? env_flags : hc_resolve_env_flags();
    const bool fuse_xr = (xr != nullptr) && ((D & 127) == 0);
    const float inv_hc = 1.0f / static_cast<float>(hc);
#if defined(__HIP_PLATFORM_AMD__) && defined(__gfx1101__)
    const bool w7_hc_eligible =
        strata::kernels::swift_w7_kq_gr_bridge::w7_gr_hc_bridge_eligible(D, hc, rank, N);
    const uint32_t w8_11_hc_mask = strata::swift_bridge::w8_to_w11_active_mask();
    const bool w11_deferred_hc_on =
        (w8_11_hc_mask & (1u << strata::swift_bridge::kW11DeferredMoeHcQsa)) != 0u;
    (void) w7_hc_eligible;
    (void) w11_deferred_hc_on;
#endif
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if ((flags & kHcEnvWave32) && hc == 4 && D == 2048 && rank == 256 &&
        is_aligned16(h) && is_aligned16(norm_w) && is_aligned16(t) && is_aligned16(x) &&
        (N == 1 || (is_aligned16(hn) && is_aligned16(rot)))) {
        if (N == 1) {   // 2-launch Wave32 fused path: low-VGPR k_hc_nd_w32 + bank-conflict-free up+mix[+fwht128]
            k_hc_nd_w32<<<rank + (q_inj ? hc : 0), 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, h, norm_w, eps, t, raw, hn);
            if (fuse_xr) {
                k_hc_up_mix_fwht_r_512<<<D / 128, 512, 0, s>>>(t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x, xr);
            } else {
                k_hc_up_mix_r_w32<4><<<D / 4, 256, 0, s>>>(t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x);
            }
            return;
        }
        k_hc_norm_rot_w32<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
        const int K = hc * D;
        switch (N) {
            case 2: run_split2_w32<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 3: run_split2_w32<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 4: run_split2_w32<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 5: run_split2<5>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 6: run_split2<6>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 7: run_split2<7>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 8: run_split2<8>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 9: run_split2<9>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 10: run_split2<10>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 11: run_split2<11>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 12: run_split2<12>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 13: run_split2<13>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 14: run_split2<14>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 15: run_split2<15>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            case 16: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
            default: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        }
        if (fuse_xr) {
            k_hc_up_mix_fwht_256<<<dim3(D / 128, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x, xr);
        } else {
            k_hc_up_mix_w32<4><<<dim3(D / 4, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);
        }
        return;
    }
#endif
    // default on for CUDA sm_75+, opt-in default-OFF on HIP (STRATA_Q4_D_HC=1 saves 81 launches/step at N=1, Delta-KLD=0)
    if (N == 1 && hc == 4 && D == 2048 && rank == 256 && (flags & kHcEnvTwoLaunch)) {   // two launches instead of three (hn holds the four group rstd values)
        k_hc_nd<<<rank + (q_inj ? hc : 0), 128, 0, s>>>(q_down, e_down, rank, q_inj ? q_inj : q_down, q_inj ? e_inj : e_down, h, norm_w, eps, t, raw, hn);
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
        if (fuse_xr) {
            k_hc_up_mix_fwht_r_512<<<D / 128, 512, 0, s>>>(t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x, xr);
        } else {
            k_hc_up_mix_r_m<4><<<D / 4, 256, 0, s>>>(t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x);
        }
#else
        if (fuse_xr) {
            strata::ling32::gpu::launch_pdl(k_hc_up_mix_fwht_r_512, dim3(D / 128), dim3(512), 0, s, t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x, xr);
        } else {
            strata::ling32::gpu::launch_pdl(k_hc_up_mix_r, dim3(D / 2), dim3(256), 0, s, t, q_up, e_up, h, norm_w, hn, hc, D, inv_hc, x);   // programmatic launch when STRATA_Q4_D_PDL is on (sm_90+), a plain launch otherwise
        }
#endif
        return;
    }
    k_hc_norm_rot<<<dim3(hc, N), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    switch (N) {
        case 1: run_split2<1>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 2: run_split2<2>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 3: run_split2<3>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 4: run_split2<4>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 5: run_split2<5>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 6: run_split2<6>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 7: run_split2<7>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 8: run_split2<8>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 9: run_split2<9>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 10: run_split2<10>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 11: run_split2<11>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 12: run_split2<12>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 13: run_split2<13>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 14: run_split2<14>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 15: run_split2<15>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        case 16: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
        default: run_split2<16>(q_down, e_down, rank, q_inj, e_inj, hc, K, rot, t, raw, s); break;
    }
    if (fuse_xr) {
        if (N == 1) {
            k_hc_up_mix_fwht_512<<<dim3(D / 128, 1), 512, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x, xr);
        } else {
            k_hc_up_mix_fwht_256<<<dim3(D / 128, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x, xr);
        }
        return;
    }
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    if (D % 4 == 0) {
        k_hc_up_mix_m<4><<<dim3(D / 4, N), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x);   // 4 positions per block: 6.4 us per call against 23.6 us for the 2-position kernel (R9700; 8 positions: 17 us, 16: 7.5 us)
        return;
    }
#endif
    switch (N) {   // CUDA: a window of 2..4 tokens in one block (the up weights are read once for all tokens)
        case 1: k_hc_up_mix<<<dim3(D / 2, 1), 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 2: k_hc_up_mix_n<2><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 3: k_hc_up_mix_n<3><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 4: k_hc_up_mix_n<4><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 5: k_hc_up_mix_n<5><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 6: k_hc_up_mix_n<6><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 7: k_hc_up_mix_n<7><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 8: k_hc_up_mix_n<8><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 9: k_hc_up_mix_n<9><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 10: k_hc_up_mix_n<10><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 11: k_hc_up_mix_n<11><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 12: k_hc_up_mix_n<12><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 13: k_hc_up_mix_n<13><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 14: k_hc_up_mix_n<14><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 15: k_hc_up_mix_n<15><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        case 16: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
        default: k_hc_up_mix_n<16><<<D / 2, 256, 0, s>>>(t, q_up, e_up, hn, hc, D, inv_hc, x); break;
    }
}

void hc_read_fused_f(const float* h, const float* norm_w, const uint8_t* w_down, const uint8_t* w_up, const uint8_t* w_inj, int hc, int D, int rank, float eps, float* hn, float* rot, float* t, float* raw,
                     float* x, cudaStream_t s, float* xr, uint32_t env_flags) {
#if defined(STRATA_USE_HIP) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    const uint32_t flags = (env_flags & kHcEnvValid) ? env_flags : hc_resolve_env_flags();
    if ((flags & kHcEnvWave32) && hc == 4 && D == 2048 &&
        is_aligned16(h) && is_aligned16(norm_w) && is_aligned16(hn) && is_aligned16(rot)) {
        k_hc_norm_rot_w32<<<dim3(hc, 1), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    } else
#else
    (void) env_flags;
#endif
    k_hc_norm_rot<<<dim3(hc, 1), 256, 0, s>>>(h, norm_w, hc, D, eps, hn, rot);
    const int K = hc * D;
    k_s8_split2f<<<rank + (w_inj ? hc : 0), 128, 0, s>>>(w_down, rank, w_inj ? w_inj : w_down, K, rot, t, raw);
    const float inv_hc = 1.0f / static_cast<float>(hc);
    if (xr != nullptr && (D & 127) == 0) {
        k_hc_up_mix_fwht_f_512<<<D / 128, 512, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x, xr);
    } else {
        k_hc_up_mix_f<<<D / 2, 256, 0, s>>>(t, w_up, hn, hc, D, inv_hc, x);
    }
}

}  // namespace strata::q4lite::gpu
