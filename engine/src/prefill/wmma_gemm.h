// src/prefill/wmma_gemm.h - RDNA3 WMMA FP16 & BF16 GEMM for Strata prefill.
#pragma once

#include <cstdint>

// Two 32 x 2048 BF16 matrices, [T, 64] FP32 result.
bool strata_pf_gdn_ab_bf16(const uint16_t* X, const uint16_t* A, const uint16_t* B,
                           float* Y, int64_t T, void* stream);

// Four contiguous BF16 weight rows, strided BF16 tokens, packed FP32 output.
bool strata_pf_inject4_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y,
                            int64_t T, int64_t K, void* stream);

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), fp16 (uint16_t)
/// W: N x K row-major (leading dim K), fp16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
bool strata_wmma_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y,
                          int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                          void* stream = nullptr);

/// Compute Y[t, n] = beta * Y[t, n] + sum_k W[n, k] * X[t, k] using RDNA3 WMMA instructions.
/// X: T x K row-major (leading dim K), bf16 (uint16_t)
/// W: N x K row-major (leading dim K), bf16 (uint16_t)
/// Y: T x N row-major with leading dimension ldy >= N, fp32 (float)
/// Returns true if executed on WMMA, false if unsupported shape/parameters (fall back to hipblas).
/// S23 (opt-in STRATA_PF_GEMM=1): Y = beta * Y + X . W^T, FP16 in, FP32 out, beta 0 or 1, K a multiple of 32,
/// T >= 64, N >= 512; the 128 x 256 / 128 x 128 grouped-order WMMA kernel. False (nothing launched) otherwise / off gfx11.
bool strata_pf_gemm_f16(const uint16_t* X, const uint16_t* W, float* Y, int64_t T, int64_t N, int64_t K, int64_t ldy,
                        float beta, void* stream = nullptr);
/// The same with row strides ldx >= K and ldw >= K (multiples of 8): a 4 KB-multiple row stride (K 2048 / 4096 /
/// 6144) camps on the memory channels, K + 64 does not (S23 gemm_probe7/8: K 6144 19 -> 35 TFLOPS).
/// S23 (STRATA_PF_HCDOWN=1): lo[t, n] = sum_k X[t, k] Wd[n, k] (n < nd) and inj[t, n] = sum_k X[t, k] Wi[n, k]
/// (n < ni) in one BF16 WMMA GEMM over X (T x K, token stride ldx >= K, a multiple of 8; Wd / Wi row-major, stride
/// K); lo T x nd and inj T x ni, FP32.  K a multiple of 64, T >= 64.  False (nothing launched) otherwise / off gfx11.
#if defined(STRATA_USE_HIP)
bool strata_pf_hcdown_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                           int64_t ni, float* lo, float* inj, int64_t T, int64_t K, void* stream = nullptr);
#else
// wmma_gemm.cu is part of the AMD builds only: another build has no such kernel (prefill.cpp then stops with its error)
inline bool strata_pf_hcdown_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t, float*, float*,
                                   int64_t, int64_t, void* = nullptr) { return false; }
#endif
/// Phase B1 (opt-in STRATA_PF_HC_FUSE=1): fused HC down + SiLU + BF16/FP16 act16 pack + inject in a single gfx11
/// Wave32 BF16 WMMA pass over padded xn16, eliminating the intermediate FP32 `lo` VRAM round-trip and `gr_silu` launch.
/// Returns false (nothing launched) on unsupported shape/device so caller falls back safely.
#if defined(STRATA_USE_HIP)
bool strata_pf_hcdown_silu_bf16(const uint16_t* X, int64_t ldx, const uint16_t* Wd, const uint16_t* Wi, int64_t nd,
                                int64_t ni, uint16_t* lo16, float* inj, int64_t T, int64_t K, float inv_hc,
                                bool out_f16, void* stream = nullptr);
#else
inline bool strata_pf_hcdown_silu_bf16(const uint16_t*, int64_t, const uint16_t*, const uint16_t*, int64_t, int64_t,
                                       uint16_t*, float*, int64_t, int64_t, float, bool, void* = nullptr) { return false; }
#endif
/// S (STRATA_HCD_EXACT=1): Y[t, n] = sum_k X[t, k] W[n, k] for N 320, K 10240 (BF16, FP32 out, X token stride ldx >= K, a
/// multiple of 8), bitwise equal to hipBLASLt solution 1176 / 1177 for that shape (its k order, StaggerU included).
/// False (nothing launched) for any other shape / off gfx11.
bool strata_pf_hcdown_exact_bf16(const uint16_t* X, int64_t ldx, const uint16_t* W, float* Y, int64_t T, int64_t N,
                                 int64_t K, void* stream = nullptr);
bool strata_pf_gemm_f16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                           int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);

/// Wave 4D-1 (opt-out STRATA_PF_DQ_GROUP=0, HIP gfx11): grouped FP16 WMMA PFG GEMM (128x256x64, SCR=0).
/// Launches up to kMaxTasks dequantized MoE experts in a single kernel grid to eliminate 60-CU starvation
/// and tail waves across per-expert gate/up and down GEMMs (bit-exact same WMMA arithmetic as pfg::kernel_bk64).
struct StrataPfGemmGroupedTask {
    const uint16_t* X;
    const uint16_t* W;
    float* Y;
    int M;
    int tile_start;
    int tile_count;
};
struct StrataPfGemmGroupedDesc {
    static constexpr int kMaxTasks = 16;
    StrataPfGemmGroupedTask t[kMaxTasks];
    int n_tasks;
    int N;
    int K;
};
#if defined(STRATA_USE_HIP)
bool strata_pf_gemm_f16_grouped(const StrataPfGemmGroupedDesc& desc, void* stream = nullptr);
#else
inline bool strata_pf_gemm_f16_grouped(const StrataPfGemmGroupedDesc&, void* = nullptr) { return false; }
#endif
/// Opt-in (STRATA_PF_FUSE_QKVZ=1, default 0, HIP-only): dual-output FP16 WMMA PFG GEMM (BK=64, BN=256).
/// Routes grouped tiles with n0 < N0 to (W0, Y0) and n0 >= N0 to (W1, Y1) in one launch, requiring
/// N0 % 256 == 0 so every block stays purely on one operand pair with zero extra VGPRs and SCR=0.
/// Returns false (nothing launched) on unsupported shape/device so caller falls back safely.
#if defined(__HIP_PLATFORM_AMD__)
bool strata_pf_fuse_qkvz_enabled();
bool strata_pf_gemm_f16_dual_n_ld(const uint16_t* X, int64_t ldx,
                                  const uint16_t* W0, int64_t ldw0, float* Y0, int64_t N0, int64_t ldy0,
                                  const uint16_t* W1, int64_t ldw1, float* Y1, int64_t N1, int64_t ldy1,
                                  int64_t T, int64_t K, float beta, void* stream = nullptr);
#else
inline bool strata_pf_fuse_qkvz_enabled() { return false; }
inline bool strata_pf_gemm_f16_dual_n_ld(const uint16_t*, int64_t,
                                         const uint16_t*, int64_t, float*, int64_t, int64_t,
                                         const uint16_t*, int64_t, float*, int64_t, int64_t,
                                         int64_t, int64_t, float, void* = nullptr) { return false; }
#endif
/// RDNA3 (gfx1101) BF16 WMMA PFG GEMM: replaces slow rocBLAS MT64x32x8 BF16 fallbacks (router, QSA indexer, PLE).
#if defined(STRATA_USE_HIP)
bool strata_pf_gemm_bf16_ld(const uint16_t* X, int64_t ldx, const uint16_t* W, int64_t ldw, float* Y, int64_t T,
                            int64_t N, int64_t K, int64_t ldy, float beta, void* stream = nullptr);
#else
inline bool strata_pf_gemm_bf16_ld(const uint16_t*, int64_t, const uint16_t*, int64_t, float*, int64_t,
                                   int64_t, int64_t, int64_t, float, void* = nullptr) { return false; }
#endif
/// True when the products above can run on the current device (the gfx11 matrix cores).  Host code that pads an
/// activation's row stride for them (STRATA_PF_PAD, prefill.cpp) must ask this first: on another card no kernel takes
/// a padded X, and Gemm::native would have to copy the rows unpadded.
#if defined(STRATA_USE_HIP)
bool strata_pf_padded_gemm_available();
#else
inline bool strata_pf_padded_gemm_available() { return false; }
#endif

bool strata_wmma_gemm_bf16(const uint16_t* X, const uint16_t* W, float* Y,
                           int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                           void* stream = nullptr);


#if defined(STRATA_WMMA_GFX11)
// Direct kernel entry for the board parity fixture. Unlike the public GDN
// dispatcher, this cannot fall back to the scalar GSU3 implementation.
bool strata_pf_gdn_ab_wmma_launch(const uint16_t* X, const uint16_t* A, const uint16_t* B,
                                  float* Y, int64_t T, void* stream);
// Indexer-query projection only: X[t,2048], W[512,2048], Y[t,512].
bool strata_wmma_qsa_query_bf16(const uint16_t* x, const uint16_t* w, float* y, int64_t t, void* stream);
// gfx1101 native shared SwiGLU: same FP16 S23 PFG products into one FP16 image.
bool strata_pf_shared_pfg_available();
bool strata_pf_shared_pfg_f16(const uint16_t* x, const uint16_t* wg, const uint16_t* wu, uint16_t* h,
                             int64_t t, int64_t ldw, void* stream);
#endif
