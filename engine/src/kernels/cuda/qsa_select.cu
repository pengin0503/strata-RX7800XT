// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_prefix.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/amd_community.hpp"
#if defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)
#include "strata/kernels/qsa_indexer_int8_hip.cuh"
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>
#endif

#include <cuda_runtime.h>
#include "strata/core/hip_wave32_primitives.cuh"

#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace strata::kernels {

#include "qsa_select_common.cuh"
#include "qsa_select_scores_gemm.cuh"
#include "qsa_select_scores_warp.cuh"
#include "qsa_select_topk_kernels.cuh"
#include "qsa_select_int8_hip.cuh"
#include "qsa_select_topk_split_sample.cuh"
#include "qsa_select_stream_k01.cuh"
#include "qsa_select_bound_k02.cuh"

bool qsa_block_scores_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                            const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                            void* stream) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slots: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (nq > MQ || !scores_multi_on()) return false;   // the single-query call would not run the multi kernel
    ScoreSlotKeys keys{};
    for (int64_t z = 0; z < nq; ++z) {
        keys.pooled[z] = pooled[z];
        keys.dead[z] = dead[z];
    }
    block_scores_slots_kernel<<<dim3(256, (unsigned) nq), SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(
        keys, q_idx, steps, max_blocks, scores, scores_early_exit());
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slots: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                  int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (groups.ng <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) {
        std::fprintf(stderr, "qsa_block_scores_slot_groups: unsupported indexer geometry\n");
        std::exit(1);
    }
    if (groups.ng > kScoreMaxGroups || !scores_multi_on()) return false;
    int max_ntok = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.ntok[g] < 1 || groups.ntok[g] > MQ || !groups.pooled[g] || !groups.dead[g]) return false;
        if (groups.ntok[g] > max_ntok) max_ntok = groups.ntok[g];
    }
    const dim3 grid(256u, (unsigned) groups.ng);
    const cudaStream_t st = (cudaStream_t) stream;
    if (max_ntok <= 4 && qsa_rows_env()) {
        if (max_ntok == 1)
            block_scores_slot_groups_rows_kernel<1><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 2)
            block_scores_slot_groups_rows_kernel<2><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else if (max_ntok == 3)
            block_scores_slot_groups_rows_kernel<3><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
        else
            block_scores_slot_groups_rows_kernel<4><<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks, scores);
    } else {
        block_scores_slot_groups_multi_kernel<<<grid, SCORE_WARPS * 32, 0, st>>>(groups, q_idx, steps, max_blocks,
                                                                                 scores, scores_early_exit());
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_slot_groups: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535) {
        std::fprintf(stderr, "qsa_block_scores: unsupported indexer geometry\n");
        std::exit(1);
    }
#if (defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)) && defined(__HIPCC__)
    if (qsa_idx8_hip_config().enabled &&
        qsa_block_scores_int8_hip(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream, active_blocks)) {
        return;
    }
#endif
    // a block past a query's n_bid returns at once: the grid need only reach the batch's largest n_bid (C-1)
    if (scores_multi_on() && nq <= MQ && active_blocks <= 0) {   // no active count: decode (captured or not) and prefill's pooled16
        // QSAROWS: STRATA_QSA_ROWS=1 (exactly) takes block_scores_rows_kernel for calls of up to 4 queries - the same bits
        const bool rows_env = qsa_rows_env();
        if (rows_env && qsa_block_scores_rows(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream)) return;
        if (scores_halve_on()) {   // Turing: block_scores_halve_kernel, the same bits
            const cudaStream_t st = (cudaStream_t) stream;
            if (nq <= 1) block_scores_halve_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else if (nq <= 2) block_scores_halve_kernel<8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else if (nq <= 4) block_scores_halve_kernel<16><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, (int) nq, max_blocks, scores);
            else {   // 5-8 queries: two calls of up to 4 (the register form; each query's scores are its own)
                block_scores_halve_kernel<16><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, 4, max_blocks, scores);
                const int rest = (int) nq - 4;
                const float* q2 = q_idx + 4 * IDX_HEADS * IDX_DIM;
                const int32_t* st2 = steps + 4 * kStepCount;
                float* sc2 = scores + 4 * max_blocks;
                if (rest <= 1) block_scores_halve_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                else if (rest <= 2) block_scores_halve_kernel<8><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
                else block_scores_halve_kernel<16><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q2, st2, rest, max_blocks, sc2);
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores halve: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
        block_scores_multi_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, (int) nq,
                                                                                     max_blocks, scores, scores_early_exit());
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // STRATA_SCORES_THREAD: 1 = on (gfx1100, gfx12), 0 = off, unset = on for gfx12 only (gfx1100: off, nothing measured here)
    // The bound is the ACTUAL live extent. A reserved 256K context never enables this by itself.
    if (active_blocks >= 16385 && active_blocks <= max_blocks && nq >= 64) {
        const int thread_env = [] {
            const char* value = std::getenv("STRATA_SCORES_THREAD");
            return value == nullptr ? -1 : (std::atoi(value) == 1 ? 1 : 0);
        }();
        const int arch = (thread_env != 0) ? scores_thread_arch() : 0;
        if (arch == 2 || (thread_env == 1 && arch == 1)) {
            static thread_local bool logged = false;
            if (!logged && (thread_env == -1 || std::getenv("STRATA_SCORES_THREAD_TRACE") != nullptr)) {
            std::fprintf(stderr, "qsa exact thread: the prompt's block scorer runs as the four-lanes-per-query kernel (nq=%lld active_blocks=%lld "
                                 "capacity=%lld; the same scores bit for bit; STRATA_SCORES_THREAD=0 turns it off)\n",
                         (long long)nq, (long long)active_blocks, (long long)max_blocks);
            logged = true;
        }
        const dim3 tgrid((unsigned)((reach + TS_BR - 1) / TS_BR), (unsigned)((nq + TS_Q - 1) / TS_Q));
        block_scores_thread_kernel<<<tgrid, 256, 0, (cudaStream_t)stream>>>(pooled, q_idx, steps, nq,
                                                                         max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned)nq, 32, 0, (cudaStream_t)stream>>>(dead, q_idx, steps,
                                                                            max_blocks, scores);
            const cudaError_t error = cudaGetLastError();
            if (error != cudaSuccess) {
                std::fprintf(stderr, "qsa exact thread: %s\n", cudaGetErrorString(error));
                std::exit(1);
            }
            return;
        }
    }
#else
    // prompt calls (an active-block count): the thread-per-head kernel, the same bits (opt-in: scores_thread_on); else the
    // warp kernel below
    if (active_blocks > 0 && scores_thread_on()) {
        const dim3 tgrid((unsigned) ((reach + TS_BR - 1) / TS_BR), (unsigned) ((nq + TS_Q - 1) / TS_Q));
        block_scores_thread_kernel<<<tgrid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                             scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores thread: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    const dim3 grid((unsigned) ((reach + SCORE_WARPS - 1) / SCORE_WARPS), (unsigned) nq);
    block_scores_kernel<<<grid, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(pooled, dead, q_idx, steps, max_blocks,
                                                                              scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_rows(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return true;
    if (nq > 4 || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    cudaStream_t st = (cudaStream_t) stream;
    const int n = (int) nq;
    if (n == 1) block_scores_rows_kernel<1><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 2) block_scores_rows_kernel<2><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else if (n == 3) block_scores_rows_kernel<3><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    else block_scores_rows_kernel<4><<<256, SCORE_WARPS * 32, 0, st>>>(pooled, dead, q_idx, steps, n, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_block_scores_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0) return;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || rows.n != nq) {
        std::fprintf(stderr, "qsa_block_scores_rows: unsupported geometry\n");
        std::exit(1);
    }
    const bool early = scores_early_exit();
    block_scores_multi_rows_kernel<<<256, SCORE_WARPS * 32, 0, (cudaStream_t) stream>>>(q_idx, steps, (int) nq,
                                                                                      max_blocks, scores, early, rows);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_rows: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_block_scores_tc(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                         int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > 65535 * TC_QT) return false;
#if defined(__HIPCC__)
    // AMD: the gfx12 (RDNA4) WMMA scorer, opt-in (STRATA_SELECT_WMMA=1): it selects slightly differently from the warp
    // kernel (254/256 queries the same), so the default keeps the warp kernel; every other target keeps it too (false)
    const bool wmma_on = [] {
        const char* v = std::getenv("STRATA_SELECT_WMMA");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    // any HIP card: the FP32 tiled scorer, opt-in as on CUDA (STRATA_SELECT_SIMT=1; another summation order than the
    // warp kernel, so the default keeps the warp kernel).  RX 6900 XT, 256 queries at 128K: 2.71 -> 0.587 ms
    // STRATA_SELECT_SIMT=2 (#2071): block_scores_simt2_kernel, 32 x 128 tiles with the next K chunk in registers (the same
    // bits as =1), as on CUDA.  RX 6900 XT, 2x, 32K / 128K prompt: +1% over =1 (E457)
    // unset: -1.  The community switch (strata/core/amd_community.hpp, STRATA_AMD_COMMUNITY_TUNING, on by default) makes mode 2
    // the default on gfx103x only (RX 6000, where #3073's contributor measured it: 119K prompt -6.5%); any value of the variable wins.
    const int simt_env = [] {
        const char* v = std::getenv("STRATA_SELECT_SIMT");
        return v == nullptr ? -1 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
    }();
    const bool rdna2_dev = sel_gfx103_device();
    const int simt_v = simt_env >= 0 ? simt_env : (rdna2_dev && strata::amd_community::tuning_on() ? 2 : 0);
    // STRATA_SELECT_ALT_MIN_TOKENS=N: the simt / WMMA scorer acts only for a read whose reach is at least N tokens (blocks of R = 4);
    // a shorter one keeps the warp kernel.  On the R9700 (p620) neither scorer gains below ~24K tokens and simt2's values move more
    // there, so the gfx12 default sets it (arch_defaults.cpp); the community simt2 default of gfx103x starts at 28,672 tokens, just under the
    // 31K its contributor measured.  Unset: no limit for a scorer the user asked for.
    if (simt_v != 0 || wmma_on) {
        const int64_t alt_min_env = [] {
            const char* v = std::getenv("STRATA_SELECT_ALT_MIN_TOKENS");
            return v != nullptr && v[0] != 0 ? (int64_t) std::atoll(v) : (int64_t) -1;
        }();
        const int64_t reach_all = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t min_tok = alt_min_env >= 0 ? alt_min_env : (simt_env < 0 && simt_v == 2 ? 28672 : 0);
        if (reach_all * R < min_tok) return false;
    }
    if (simt_v != 0 && !(wmma_on && sel_gfx12_device())) {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const bool rdna2 = rdna2_dev;
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: FP32 tiled scorer (STRATA_SELECT_SIMT=%d), tiles %s\n", simt_v,
                         simt_v == 2 ? "simt2 32x128 (#2071)" : rdna2 ? "32/128/16/8 (gfx103x)" : "32/64/32/4");
        if (simt_v == 2) {
            const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
            if (grid.y > 65535) return false;
            block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                       max_blocks, reach, scores);
            block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                    scores);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt2): %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
        return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream, rdna2);
    }
    if (!wmma_on || !sel_gfx12_device()) return false;
    {
        const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
        const int64_t per = (int64_t) 4 * WITER * 16;
        const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + WQT - 1) / WQT));
        block_scores_wmma_kernel<<<grid, 128, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach, scores);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
#else
    {   // sm_80 or newer (TF32 MMA); an older card keeps the warp kernel
        static std::atomic<int> cc_major[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        int raw_major = cc_major[dev].load(std::memory_order_acquire);
        if (raw_major == 0) {
            int major = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            raw_major = major;
            cc_major[dev].store(raw_major, std::memory_order_release);
        }
        // STRATA_QSA_WARP=1|select (an A/B arm): the pre-sm_80 kernels on any card, as RTX 20 runs them
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int eff_major = (w && (!std::strcmp(w, "1") || !std::strcmp(w, "select"))) ? 7 : strata::cc_major_of(raw_major);
        if (eff_major < 8) {
            // no TF32 tensor cores: the FP32 tiled kernel, opt-in (STRATA_SELECT_SIMT=1): its sum order differs from the
            // warp kernel's, so the default stays the caller's warp kernel and the output bytes stay the same
            // STRATA_SELECT_SIMT=2: block_scores_simt2_kernel (the same bits as =1, larger tiles)
            const int simt = [] {
                const char* v = std::getenv("STRATA_SELECT_SIMT");
                return v == nullptr ? 0 : v[0] == '1' ? 1 : v[0] == '2' ? 2 : 0;
            }();
            if (!simt) return false;
            const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
            if (simt == 2) {
                // STRATA_SIMT2_TILE=2: 64 x 64 tiles (measured slower: 400K 3.00 vs 2.82 ms)
                const int tile = [] { const char* v = std::getenv("STRATA_SIMT2_TILE"); return v ? std::atoi(v) : 1; }();
                if (tile != 2) {
                    const dim3 grid((unsigned) ((reach + 127) / 128), (unsigned) ((nq + 31) / 32));
                    if (grid.y > 65535) return false;
                    block_scores_simt2_kernel<32, 128><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                               max_blocks, reach, scores);
                } else {
                    const dim3 grid((unsigned) ((reach + 63) / 64), (unsigned) ((nq + 63) / 64));
                    if (grid.y > 65535) return false;
                    block_scores_simt2_kernel<64, 64><<<grid, 256, 0, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq,
                                                                                              max_blocks, reach, scores);
                }
                block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks,
                                                                                        scores);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (simt): %s\n", cudaGetErrorString(e)); std::exit(1); }
                return true;
            }
            return block_scores_simt(pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, (cudaStream_t) stream,
                                     false);
        }
    }
    static std::atomic<bool> attr[64] = {};   // the shared-memory opt-in is per device (a layer split runs it on several)
    int adev = 0;
    if (cudaGetDevice(&adev) != cudaSuccess || adev < 0 || adev >= 64) {
        cudaGetLastError();
        return false;
    }
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    if (!attr[adev].load(std::memory_order_acquire)) {
        if (cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        attr[adev].store(true, std::memory_order_release);
    }
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t per = (int64_t) TC_NB * TC_ITER;
    const dim3 grid((unsigned) ((reach + per - 1) / per), (unsigned) ((nq + TC_QT - 1) / TC_QT));
    block_scores_tc_kernel<<<grid, 128, bytes, (cudaStream_t) stream>>>(pooled, q_idx, steps, nq, max_blocks, reach,
                                                                         scores);
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, (cudaStream_t) stream>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores_tc: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

void qsa_block_topk_ref(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                        const QsaShapes& s, int32_t* ids, void* stream) {
    if (nq <= 0) return;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    block_topk_kernel<<<(unsigned) nq, TOPK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

#if !defined(__HIPCC__)
// Only Turing has a retained model measurement for this CUDA dispatch. Other CUDA devices keep the capacity rule
// (the RTX 5070 regression below). Cache the properties per calling thread; layer-split device switches are checked.
static bool topk_active_turing_device() {
    const auto* p = qsa_current_device_props();
    return p != nullptr && ((p->major == 7 && p->minor == 5) || sm70_default_on(p->major, p->minor));
}
#endif

bool qsa_block_topk_cluster(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                            const QsaShapes& s, int32_t* ids, void* stream) {
#if defined(__HIPCC__)
    (void) scores; (void) steps; (void) nq; (void) max_blocks; (void) cap; (void) s; (void) ids; (void) stream;
    return false;
#else
    if (nq <= 0) return true;
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s) || nq > 65535 || max_blocks <= 0) return false;
    const size_t smem = (size_t) ((max_blocks + CL_N - 1) / CL_N) * sizeof(uint32_t);
    // Per device (a layer split runs on several): 1 the cluster kernel runs here, 2 it does not. It needs sm_90+ (the
    // card's, or STRATA_EMULATE_CC's) AND code built for it: a build with only older code JIT-compiles their PTX, whose
    // copy of this kernel is a trap - the function's PTX version says which. `opt`: the dynamic shared memory opted in.
    static std::atomic<int> ok[64] = {};
    static std::atomic<size_t> opt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int ok_val = ok[dev].load(std::memory_order_acquire);
    if (ok_val == 0) {
        int major = 0;
        cudaFuncAttributes fa{};
        const bool code = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, block_topk_cluster_kernel) == cudaSuccess && fa.ptxVersion >= 90 &&
                          fa.binaryVersion >= 90;
        cudaGetLastError();
        ok_val = code ? 1 : 2;
        ok[dev].store(ok_val, std::memory_order_release);
    }
    if (ok_val != 1) return false;
    if (smem > opt[dev].load(std::memory_order_acquire)) {   // a larger capacity: opt in, and check that a cluster of CL_N such CTAs can be resident
        int clusters = 0;
        cudaLaunchConfig_t q{};
        cudaLaunchAttribute qa[1];
        qa[0].id = cudaLaunchAttributeClusterDimension;
        qa[0].val.clusterDim.x = CL_N;
        qa[0].val.clusterDim.y = 1;
        qa[0].val.clusterDim.z = 1;
        q.gridDim = dim3(CL_N, 1, 1);
        q.blockDim = dim3(CL_T, 1, 1);
        q.dynamicSmemBytes = smem;
        q.attrs = qa;
        q.numAttrs = 1;
        if (cudaFuncSetAttribute(block_topk_cluster_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) !=
                cudaSuccess ||
            cudaOccupancyMaxActiveClusters(&clusters, block_topk_cluster_kernel, &q) != cudaSuccess || clusters < 1) {
            cudaGetLastError();
            return false;    // this capacity takes the one-CTA kernels; a smaller one may still fit
        }
        size_t prev = opt[dev].load(std::memory_order_relaxed);
        while (prev < smem &&
               !opt[dev].compare_exchange_weak(prev, smem, std::memory_order_release, std::memory_order_relaxed)) {}
    }
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = CL_N;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(CL_N, (unsigned) nq, 1);
    cfg.blockDim = dim3(CL_T, 1, 1);
    cfg.dynamicSmemBytes = smem;
    cfg.stream = (cudaStream_t) stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    const cudaError_t e = cudaLaunchKernelEx(&cfg, block_topk_cluster_kernel, scores, steps, max_blocks, cap, ids);
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk cluster: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
#endif
}

static void qsa_block_topk_impl(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks,
                                int64_t cap, const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks,
                                bool old) {
    // keys in registers when every query's blocks fit (contexts up to ~135K cells), else (CUDA) the same threads
    // reading them from memory; the same ids. STRATA_TOPK_OLD=1: the original kernel
    if (nq <= 0) return;
#if !defined(__HIPCC__)
    // sm_90+: a cluster of CL_N CTAs per query for the calls of a few queries (decode windows); the same ids.
    // STRATA_QSA_CLUSTER=0: the one-CTA kernels below
    const bool cluster = env_default_on("STRATA_QSA_CLUSTER");
    if (cluster && !old && nq <= CL_MAXQ && qsa_block_topk_cluster(scores, steps, nq, max_blocks, cap, s, ids, stream))
        return;
#endif
#if !defined(__HIPCC__)
    // Turing decode (a window's few queries, no block count): the split kernels above; the same ids
    if (!old && active_blocks <= 0 && max_blocks >= 16384 && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s) && topk_split_device() &&
        qsa_block_topk_split(scores, steps, nq, max_blocks, cap, ids, (cudaStream_t) stream)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk (split): %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
#endif
    // the blocks a query can have: the call's active count when the caller knows it (the prompt path), else the capacity.
    // Decode (no count) keeps the capacity rule and the original register width: nothing changes there.
#if defined(__HIPCC__)
    const bool counted = active_blocks > 0;
#else
    // Turing: --max-context 262144 makes the stride 65538, even while a 131K prompt's active blocks fit in
    // TK_T * TK_PER registers. Use the prefill bound on sm_75, keeping max_blocks as the score-row stride.
    // Other CUDA devices keep 0.1.32's capacity rule: #337 was measured on RDNA4, and RTX 5070 64K prompts were
    // 1-3% slower. Decode/captured graphs omit the bound and never query the device here.
    bool counted = false;
    if (!old && active_blocks > 0 && active_blocks <= max_blocks &&
        std::getenv("STRATA_TOPK_CAPACITY_GUARD") == nullptr) {
        // STRATA_TOPK_ACTIVE_ANY=1 (tests): the Turing dispatch on any CUDA card, so qsa_topk_active_parity checks it
        // on whatever card runs the tests (the kernels are the same on every architecture)
        const char* any_v = std::getenv("STRATA_TOPK_ACTIVE_ANY");
        const bool any_card = (any_v != nullptr && any_v[0] == '1');
        counted = any_card || topk_active_turing_device();
    }
#endif
    const int64_t reach = counted && active_blocks < max_blocks ? active_blocks : max_blocks;
    const int64_t fit = (int64_t) TK_T * (counted ? TK_PER_MAX : TK_PER);
#if defined(__HIPCC__)
    // gfx1201: below ~28K cells (7,168 blocks) the 1,024-thread kernel's fixed cost loses to the ref.  STRATA_TOPK_REG_MIN_BLOCKS
    // moves the line (0: the register kernel always); gfx1151's table sets 4096, the crossover with the cooperative scan
    bool too_small = false;
    if (!old && counted) {
        const char* v = std::getenv("STRATA_TOPK_REG_MIN_BLOCKS");
        const int64_t kRegMinBlocks = (v != nullptr) ? (int64_t) std::atoll(v) : (int64_t) 7168;
        too_small = reach < kRegMinBlocks;
    }
    // campaign3: `reach > fit` no longer forces the ref radix - the wide kernel below takes it (same ids).
#else
    constexpr int64_t kWideMinBlocks = 4608;   // RTX 3060: a prompt batch below ~18K cells is faster on the ref
    const bool too_small = reach > fit && active_blocks > 0 && active_blocks < kWideMinBlocks;
#endif
    if (old || too_small) {
        qsa_block_topk_ref(scores, steps, nq, max_blocks, cap, s, ids, stream);
        return;
    }
    if (s.idx_block != R || cap < qsa_selection_width(kTopkMaxCells, s)) {
        std::fprintf(stderr, "qsa_block_topk: unsupported geometry or cap\n");
        std::exit(1);
    }
    // Turing prefill (the `counted` bound) above ~90K cells (22,528 blocks): the wide kernel, which reads the keys
    // coalesced, instead of the register kernel's uncoalesced per-thread runs (PR #743: 131K, 1.03 -> 0.75 ms); the
    // same ids.  STRATA_TOPK_STREAM=0 restores the register kernel there.
    // campaign3: on HIP too (was CUDA-only; gfx11 has no sm_90 cluster path and fell to the ref radix past the
    // register kernel's reach - the deep-decode top-k cost).  Same ids as the ref kernel.
    const bool use_wide = (reach > fit) || (counted && reach > 22528 && [] {
        const char* v = std::getenv("STRATA_TOPK_STREAM");
        return v == nullptr || v[0] != '0';
    }());
#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
    // Gate on the graph's fixed capacity (or prefill active_blocks), never a live
    // decode length. The device reads each replay's true n_bid, n_kv and width
    // from the step record.
    const auto* prefix_dev = s.idx_top_k == 2048 && cap == 2051 && env_is_1("STRATA_QSA_PREFIX")
                                 ? qsa_current_device_props()
                                 : nullptr;
    const bool prefix_gfx1101 =
        prefix_dev != nullptr && prefix_dev->warp_size == 32 && gfx_arch_is(prefix_dev->gcn_arch_name, "gfx1101");
    const bool wave_gfx1101 = prefix_gfx1101 && env_is_1("STRATA_SHELF_QSA_WAVE");
    if (!use_wide && !prefix_gfx1101 && reach <= (int64_t) TK_T * TK_PER && env_is_1("STRATA_SHELF_QSA_RADIX11")) {
        const auto* p = qsa_current_device_props();
        if (p && p->warp_size == 32 && gfx_arch_is(p->gcn_arch_name, "gfx1101")) {
            if (reach <= (int64_t) TK_T * 11) {
                block_topk_radix11_kernel<11><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            } else if (reach <= (int64_t) TK_T * 19) {
                block_topk_radix11_kernel<19><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            } else {
                block_topk_radix11_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            }
            static thread_local bool reported_r11 = false;
            if (!reported_r11) {
                std::fprintf(stderr, "qsa topk: gfx1101 shelf-radix11 (11/11/10) selected stride=%lld reach=%lld
",
                             (long long) max_blocks, (long long) reach);
                reported_r11 = true;
            }
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk radix11: %s
", cudaGetErrorString(e)); std::exit(1); }
            return;
        }
    }
#endif
    if (use_wide) {   // past the register kernel's reach, or Turing's band
#if !defined(__HIPCC__)
        if (counted && nq <= TS_MAXQ && reach > 28672 && topk_sample_on()) {   // one read of the scores (below ~115K cells the wide kernel is as fast)
            block_topk_sample_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
            block_topk_wide_kernel<true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        } else
#endif
#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
        if (prefix_gfx1101) {
            block_topk_wide_kernel<false, true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                scores, steps, max_blocks, cap, ids);
            static thread_local bool reported_wide = false;
            if (!reported_wide) {
                std::fprintf(stderr, "qsa topk: gfx1101 prefix wide selected stride=%lld\n", (long long) max_blocks);
                reported_wide = true;
            }
        } else
#endif
        block_topk_wide_kernel<false><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else if (reach <= (int64_t) TK_T * 11) {
#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
        if (prefix_gfx1101 && reach >= 2048) {
            if (wave_gfx1101)
                block_topk_shelf_wave_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            else
                block_topk_reg_kernel<11, true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            static thread_local bool reported = false;
            if (!reported) {
                std::fprintf(stderr, "qsa topk: gfx1101 %s register<11> selected stride=%lld\n",
                             wave_gfx1101 ? "shelf-wave" : "prefix", (long long) max_blocks);
                reported = true;
            }
        } else
#endif
        {
            block_topk_reg_kernel<11><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        }
    } else if (reach <= (int64_t) TK_T * 19) {
#if defined(__HIPCC__) && defined(STRATA_USE_HIP)
        if (prefix_gfx1101) {
            if (wave_gfx1101)
                block_topk_shelf_wave19_kernel<<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            else
                block_topk_reg_kernel<19, true><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(
                    scores, steps, max_blocks, cap, ids);
            static thread_local bool reported19 = false;
            if (!reported19) {
                std::fprintf(stderr, "qsa topk: gfx1101 %s register<19> selected stride=%lld\n",
                             wave_gfx1101 ? "shelf-wave" : "prefix", (long long) max_blocks);
                reported19 = true;
            }
        } else
#endif
        {
            block_topk_reg_kernel<19><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        }
    } else if (reach <= (int64_t) TK_T * TK_PER) {
        block_topk_reg_kernel<TK_PER><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    } else {
        block_topk_reg_kernel<TK_PER_MAX><<<(unsigned) nq, TK_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

void qsa_block_topk(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                    const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks) {
    if (nq <= 0) return;
    qsa_block_topk_impl(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks, topk_old_env());
}

// STRATA_SCORES_DX: 0 off, 1 on for any CUDA or ROCm/HIP Wave32 card; unset: on for CUDA cc 6.x/7.0 only,
// default-OFF on ROCm/HIP (__HIP_PLATFORM_AMD__ / gfx1101) so default ΔKLD=0.0.
// `sms`: the device's multiprocessors / CUs (the grid: as many CTAs as fit on each).
static bool scores_dx_device(int& sms) {
    const int env = [] {
        const char* v = std::getenv("STRATA_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (env <= 0) return false;
    const auto* p = qsa_current_device_props();
    sms = (p != nullptr && p->warp_size == 32) ? p->multi_processor_count : 0;
    return sms > 0;
#else
    if (env == 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    static thread_local int cached_device = -1, cached_sms = 0;
    static thread_local bool pascal = false;
    if (dev != cached_device) {
        int major = 0, minor = 0;
        pascal = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                 cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                 (strata::cc_major_of(major) == 6 || sm70_default_on(major, minor));
        if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) cached_sms = 0;
        cudaGetLastError();
        cached_device = dev;
    }
    sms = cached_sms;
    return sms > 0 && (env > 0 || pascal);
#endif
}

// Opt-in (default OFF, ΔKLD=0.0 when unset): PR #8527 NQ=16 single-pass block_scores_dx.
static bool scores_dx_nq16_on() {
    const bool on = env_is_1("STRATA_SCORES_DX_NQ16");
    return on;
}

template <int NQ>
static bool scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                             float* scores, int sms, cudaStream_t st) {
    constexpr size_t kDxGfx1101MaxLdsBytes = 65536u;
    const size_t smem = (size_t) (DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB) * sizeof(float);
    const size_t total_lds = smem + sizeof(int64_t) * (size_t) NQ;   // dynamic dx_smem + static s_nbid[NQ]
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    // Explicit <= 64 KiB LDS guard for gfx1101 (NQ=16 uses 57,856 B dynamic + 128 B static = 57,984 B <= 65,536 B).
    if (total_lds > kDxGfx1101MaxLdsBytes) return false;
#endif
    static thread_local int per_sm[64][17] = {};          // CTAs per multiprocessor, by device and NQ (1..8, 16)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    int& occ = per_sm[dev][NQ];
    if (occ == 0) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
        const auto* p = qsa_device_props_for(dev);
        if (p == nullptr || p->shared_mem_per_block < total_lds) {
            occ = -1;
        }
#else
        if (smem > 49152) {
            int max_smem = 0;
            if (cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
                (size_t) max_smem < smem ||
                cudaFuncSetAttribute(block_scores_dx_kernel<NQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) != cudaSuccess) {
                cudaGetLastError();
                occ = -1;
            }
        }
#endif
        if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, block_scores_dx_kernel<NQ>, DX_T, smem) !=
                             cudaSuccess || occ < 1)) {
            cudaGetLastError();
            occ = 2;
        }
    }
    if (occ < 0) return false;
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
    const unsigned grid = (unsigned) (want < tiles ? want : tiles);
    block_scores_dx_kernel<NQ><<<grid, DX_T, smem, st>>>(pooled, q_idx, steps, max_blocks, scores);
    return true;
}

static bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, float* scores, void* stream, bool nq16_checked) {
    int sms = 0;
    if (nq < 1 || (nq > MQ && !(nq == 2 * MQ && nq16_checked)) || max_blocks <= 0 || !scores_dx_device(sms))
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    bool launched = false;
    switch (nq) {
        case 1: launched = scores_dx_launch<1>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 2: launched = scores_dx_launch<2>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 3: launched = scores_dx_launch<3>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 4: launched = scores_dx_launch<4>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 5: launched = scores_dx_launch<5>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 6: launched = scores_dx_launch<6>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 7: launched = scores_dx_launch<7>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 8: launched = scores_dx_launch<8>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 16: launched = scores_dx_launch<16>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        default: return false;
    }
    if (!launched) return false;
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (dx): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// STRATA_TOPK_MULTI: 0 off, 1 on for any CUDA or ROCm/HIP Wave32 card and capacity; unset: on for CUDA cc 6.x/7.0
// past the register kernel's reach, default-OFF on ROCm/HIP (__HIP_PLATFORM_AMD__ / gfx1101) so default ΔKLD=0.0.
static int topk_multi_mode() {
    const int env = [] {
        const char* v = std::getenv("STRATA_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    if (env <= 0) return 0;
    const auto* p = qsa_current_device_props();
    return (p != nullptr && p->warp_size == 32) ? 1 : 0;
#else
    if (env >= 0) return env != 0 ? 1 : 0;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return 0; }
    static thread_local int cached_device = -1;
    static thread_local int mode = 0;
    if (dev != cached_device) {
        int major = 0, minor = 0;
        mode = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               (strata::cc_major_of(major) == 6 || sm70_default_on(major, minor)) ? 2 : 0;
        cudaGetLastError();
        cached_device = dev;
    }
    return mode;
#endif
}

static bool qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 int32_t* ids, void* stream, int32_t* scratch) {
    // CTAs per query from the capacity (the grid is fixed in a captured graph; each CTA's share follows n_bid): one per
    // 2,048 blocks, at most MT_NMAX. STRATA_TOPK_MULTI_N: a fixed count (tests)
    const int n_env = [] { const char* v = std::getenv("STRATA_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > MT_NMAX ? MT_NMAX : n;
    const dim3 grid((unsigned) n, (unsigned) nq);
    const cudaStream_t st = (cudaStream_t) stream;
    block_topk_multi_hist_kernel<0><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<1><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<2><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<3><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_count_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_emit_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, cap, ids, scratch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

// ---- STRATA_SELECT_LONG (verify.cpp, opt-in): the decode select past ~64K cells (PR #8516 + ROCm/HIP Wave32).
// Opt-in default-OFF on ROCm/HIP (requires STRATA_TOPK_MULTI=1 / STRATA_SCORES_DX=1; ΔKLD=0.0 when off).
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
    return (nq < MT_MAXQ ? nq : MT_MAXQ) * (int64_t) MT_Q_INTS;
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
    if (nq <= 0) return;
    // several CTAs per query through the caller's scratch (decode calls: no active count, a few queries)
    const bool old = topk_old_env();
    if (multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        const int mode = topk_multi_mode();
        if ((mode == 1 || (mode == 2 && max_blocks > (int64_t) TK_T * TK_PER)) &&
            qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
    qsa_block_topk_impl(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks, old);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
    if (nq > 0 && active_blocks <= 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R &&
        (nq <= MQ || nq == 2 * MQ) && scores_multi_on()) {
        const bool nq16_ok = (nq <= MQ) || scores_dx_nq16_on();
        if (nq16_ok && qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream, nq16_ok))
            return;
    }
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}


#include "qsa_select_hier_hip.cuh"
#include "qsa_select_two_stage_hip.cuh"
#include "qsa_select_two_pass.cuh"

// ---- 3-K01: Chunked QSA score-and-merge selection ----
bool qsa_stream_select_on() {
    static const bool on = env_is_1("STRATA_QSA_STREAM_SELECT");
    return on;
}
int64_t qsa_stream_select_min_blocks() {
    static const int64_t min_b = [] {
        const char* v = std::getenv("STRATA_QSA_STREAM_SELECT_MIN");
        return (v != nullptr && v[0] != '\0') ? (int64_t) std::atoll(v) : (int64_t) 4096;
    }();
    return min_b;
}
uint64_t qsa_stream_select_scratch_bytes(int64_t sel_batch, int64_t cap) {
    if (sel_batch <= 0 || cap <= 0 || (cap + R - 1) / R > K01_MAX_KEEP) return 0;
    return k01_scratch_bytes_impl(sel_batch);
}
bool qsa_block_select_stream(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                             int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap, const QsaShapes& s,
                             int32_t* ids, void* scratch, uint64_t scratch_bytes, void* stream,
                             int64_t active_blocks) {
    if (nq <= 0) return true;
    const int k_keep = (int) ((cap + R - 1) / R);
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        k_keep <= 0 || k_keep > K01_MAX_KEEP || nq > nq_cap || scratch == nullptr ||
        scratch_bytes < k01_scratch_bytes_impl(nq_cap)) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks <= max_blocks) ? active_blocks : max_blocks;
    const int64_t max_complete = reach > 0 ? (reach - 1) : 0;  // blocks 0..n_bid-1
    const K01ScratchLayout lay = k01_bind_scratch(scratch, nq_cap);
    const cudaStream_t st = (cudaStream_t) stream;

    int ci = 0;
    for (int64_t c0 = 0; c0 < max_complete; c0 += K01_CHUNK_BLOCKS, ++ci) {
        const int64_t c1 = (c0 + K01_CHUNK_BLOCKS < max_complete) ? (c0 + K01_CHUNK_BLOCKS) : max_complete;
        const int64_t clen = c1 - c0;
        const dim3 sgrid((unsigned) ((clen + SCORE_WARPS - 1) / SCORE_WARPS),
                         (unsigned) ((nq + K01_SCORE_Q - 1) / K01_SCORE_Q));
        k01_score_chunk_kernel<<<sgrid, SCORE_WARPS * 32, 0, st>>>(pooled, q_idx, steps, nq, c0, c1, lay.tile_scores);
        const K01Cand* in_list  = (ci & 1) ? lay.list_b : lay.list_a;
        K01Cand*       out_list = (ci & 1) ? lay.list_a : lay.list_b;
        k01_merge_chunk_kernel<<<(unsigned) nq, K01_T, 0, st>>>(lay.tile_scores, in_list, out_list, steps, c0, c1,
                                                                k_keep);
    }
    k01_score_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, lay.tail_scores);
    k01_finalize_topk_kernel<<<(unsigned) nq, K01_T, 0, st>>>(lay.list_a, lay.list_b, lay.tail_scores, steps, cap,
                                                              k_keep, ids);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_stream: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ---- 3-K02: Exact upper/lower-bound group pruning ----
bool qsa_bound_prune_on() {
    static const bool on = env_is_1("STRATA_QSA_BOUND_PRUNE");
    return on;
}
bool qsa_bound_stats_on() {
    static const bool on = env_is_1("STRATA_QSA_BOUND_STATS");
    return on;
}
bool qsa_block_scores_pruned(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                             int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores,
                             const QsaBoundLayerState& layer, const QsaBoundScratch& scratch, void* stream) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R || nq > MQ || nq > scratch.max_nq ||
        layer.grp_min == nullptr || layer.grp_max == nullptr || layer.grp_valid == nullptr ||
        layer.grp_built == nullptr || layer.grp_sig == nullptr || layer.max_groups <= K02_SEED_GRPS ||
        scratch.ub == nullptr || scratch.seed_mask == nullptr || scratch.tau_key == nullptr ||
        scratch.prune_active == nullptr || scratch.max_groups < layer.max_groups) {
        return false;
    }
#if (defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP)) && defined(__HIPCC__)
    if (qsa_idx8_hip_config().enabled) return false;  // 3-K02 targets FP32 pooled keys (INDEXER_INT8 off)
#endif
    const cudaStream_t st = (cudaStream_t) stream;
    const unsigned sync_grid = (unsigned) (layer.max_groups < 64 ? layer.max_groups : 64);
    k02_sync_groups_kernel<<<sync_grid, K02_T, 0, st>>>(pooled, steps, layer.grp_min, layer.grp_max, layer.grp_valid,
                                                        layer.grp_built, layer.grp_sig, layer.max_groups);
    k02_sync_commit_kernel<<<1, 32, 0, st>>>(pooled, steps, layer.grp_built, layer.grp_sig, layer.max_groups);
    const unsigned ub_grid = (unsigned) ((layer.max_groups + SCORE_WARPS - 1) / SCORE_WARPS);
    k02_group_ub_kernel<<<(ub_grid < 256u ? ub_grid : 256u), SCORE_WARPS * 32, 0, st>>>(
        layer.grp_min, layer.grp_max, layer.grp_valid, q_idx, steps, (int) nq, layer.max_groups, scratch.ub);
    k02_seed_and_thresh_kernel<<<(unsigned) nq, K02_T, 0, st>>>(
        pooled, q_idx, steps, scratch.ub, max_blocks, layer.max_groups, scores, scratch.seed_mask,
        scratch.tau_key, scratch.prune_active);
    k02_score_remaining_kernel<<<256, SCORE_WARPS * 32, 0, st>>>(
        pooled, dead, q_idx, steps, layer.grp_valid, scratch.ub, scratch.seed_mask, scratch.tau_key,
        scratch.prune_active, (int) nq, max_blocks, layer.max_groups, scores, scratch.stats);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_scores_pruned: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace strata::kernels
